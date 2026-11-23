// The top bar is the same in every room: where you are, the musical clock and
// the health of the rig — everything spec §10 wants legible at a glance from
// the booth. Nothing in it moves when you change rooms, and things that come and
// go (an agent edit, a failed reload, an unlocked layout) sit at the left end of
// the status cluster, so they never push the tempo or the health strip around.

import { useEffect, useRef, useState } from 'react';
import { resyncBeat, setBpm, tapTempo } from '../state/actions';
import { adoptAgentScene } from '../state/sceneCommit';
import { useStore, type Route } from '../state/store';
import { showEngineLimits } from '../routes/Debug';
import { Btn, Dot, Kbd, MenuRow } from '../ui/primitives';
import { Popover } from '../ui/Popover';
import { resetLayout, setLayoutLocked, useLayout } from '../ui/layoutStore';
import { useTelemetryDemand } from '../api/telemetryDemand';
import { ProjectMenu } from './ProjectMenu';
import { openSetup } from '../state/setup';
import { AudioLamp } from './AudioLamp';
import { LedLamp } from './LedLamp';
import { MidiLamp } from './MidiConfig';
import { activeMode, connected, setMapping, templateOf, useMidi } from '../state/midi';
import { HubLamp } from './HubLamp';
import { OutputPill } from './OutputPill';
import { JobsPill } from './JobsPill';
import { restartEngine } from '../state/actions';
import { engineStatus } from '../api/ipc';
import { markFreeze } from '../api/frameMonitor';

// The tab bar holds the rooms you live in. Align (once per load-in) and
// Debug sit one click down in the ⚙ menu, with the panel-layout lock.
// The Show room has no tab of its own: its CUE | LIVE toggle (`AimTabs`) enters it
// and sets the aim, and follows the aim when a clip click moves it.
const ROUTES: { id: Route; label: string; key: string; hint: string }[] = [
  { id: 'studio', label: 'Studio', key: '⌘0', hint: 'Make, browse and label content' },
];
const MENU_ROUTES: { id: Route; label: string; key: string; hint: string }[] = [
  { id: 'align', label: 'Align', key: '⌘3', hint: 'Land the light on the surface — once per load-in' },
  { id: 'debug', label: 'Debug', key: '⌘4', hint: 'Engine internals: logs, reloads, frame timing' },
];

export function TopBar() {
  const route = useStore((s) => s.route);
  const setRoute = useStore((s) => s.setRoute);
  const agentEdit = useStore((s) => s.agentEdit);
  const hot = useStore((s) => s.hotReload);
  const tooHeavy = !!hot && !hot.ok && (hot.message ?? '').startsWith('too heavy');
  const setShowHelp = useStore((s) => s.setShowHelp);
  const devBuild = useDevBuild();

  return (
    // Narrow windows (< xl, 1280 px): only the project name shrinks
    // (truncates); everything else is shrink-0 and sheds labels instead —
    // the logo steps down a size, the BPM caption and the health cells' words
    // go, the dots and numbers stay. Squeezing the deck pill overlapped its labels.
    <header className="relative isolate flex items-center gap-2 xl:gap-3 h-12 px-3 bg-panel border-b border-line shrink-0 min-w-0">
      {/* A dev build tints the bar amber, fading out downward; the logo's tooltip says why. */}
      {devBuild && <div className="absolute inset-0 -z-10 bg-gradient-to-b from-amber/[0.14] to-transparent pointer-events-none" />}
      {/* Where your hands are, visible from anywhere: cool on a cue, red where
          they reach the wall (aimed at it, and Align's warp + test patterns). */}
      <div className={'absolute inset-x-0 top-0 h-px ' + (route === 'show' || route === 'align' ? 'bg-deck/40' : 'bg-line2')} />
      <img src="/wzrd-logo.svg" alt="WZRD" title={devBuild ?? undefined} draggable={false} className="block h-5 xl:h-6 w-auto mr-1 shrink-0 select-none" />
      <ProjectMenu />
      <nav className="flex items-center gap-0.5 rounded-lg bg-bg border border-line p-[3px] shrink-0">
        {ROUTES.map((r) => (
          <button
            key={r.id}
            onClick={() => setRoute(r.id)}
            title={`${r.hint} (${r.key})`}
            className={
              'h-7 w-[72px] flex items-center justify-center gap-1.5 rounded-md text-[12px] font-medium whitespace-nowrap transition-colors ' +
              (route !== r.id ? 'text-fg3 hover:text-fg' : 'bg-raised text-fg shadow-inset')
            }
          >
            {r.label}
          </button>
        ))}
        <AimTabs />
        {/* A menu room shows as a tab while you're in it, so you can see where you are. */}
        {MENU_ROUTES.filter((r) => r.id === route).map((r) => (
          <span
            key={r.id}
            title={`${r.hint} (${r.key}) — leave via Studio / Cue / Live`}
            className="h-7 px-2.5 xl:px-3 rounded-md text-[12px] font-medium whitespace-nowrap bg-raised text-fg shadow-inset flex items-center"
          >
            {r.label}
          </span>
        ))}
      </nav>

      {/* The status cluster takes the free space, right-aligned. Below ~1200 px
          it can't all fit: it clips from its left edge (tempo first), so the
          health strip, ⚙ and ? always stay on screen. Its popovers portal. */}
      <div className="flex-1 min-w-0 overflow-hidden flex items-center justify-end gap-2 xl:gap-3">
        {agentEdit && (
          <button
            onClick={() => adoptAgentScene().catch((e) => console.error('adopt agent scene:', e))}
            className="h-7 px-2.5 shrink-0 whitespace-nowrap text-[11px] font-semibold rounded-md bg-amber/15 text-amber border border-amber/60 hover:bg-amber/25"
            title={`The AI edited the design scene (r${agentEdit.rev}): ${agentEdit.summary}\nClick to save it to scene.json`}
          >
            ✦ AI edit · ADOPT
          </button>
        )}
        {/* Hot-reload status: only a failure shows (a clean apply adds nothing). A
            probe refusal ("too heavy to load") says so and links to the limits. */}
        {hot && !hot.ok && (
          <button
            disabled={!tooHeavy}
            onClick={showEngineLimits}
            className={
              'flex items-center gap-1.5 h-7 px-2 rounded-md border border-bad/60 bg-bad/10 text-[11px] text-bad max-w-[160px] xl:max-w-[220px] shrink-0 ' +
              (tooHeavy ? 'hover:bg-bad/20' : 'cursor-default')
            }
            title={
              (tooHeavy ? 'This shader is too resource-intensive for its current settings.\n' : '') +
              `${hot.target} FAILED — the last good version keeps playing` +
              (hot.probe ? `\nGPU probe: ${hot.probe.band}, ~${hot.probe.predicted_p95_ms.toFixed(1)} ms/frame predicted` : '') +
              (hot.message ? '\n' + hot.message : '') +
              (tooHeavy ? '\nClick: the engine limits (Debug room)' : '')
            }
          >
            <Dot tone="bad" />
            <span className="truncate">{tooHeavy ? 'Too heavy — kept last good' : 'Error — kept last good'}</span>
          </button>
        )}
        <LayoutUnlockedChip />

        <Tempo />
        <OutputPill />
        <JobsPill />
        <HubLamp />
        <Health />
      </div>

      <SetupMenu />
      <LagButton />
      <button
        onClick={() => setShowHelp(true)}
        title="Keyboard shortcuts (?)"
        className="h-7 w-7 shrink-0 rounded-md text-[12px] font-semibold border border-transparent text-fg3 hover:text-fg hover:bg-raised"
      >
        ?
      </button>
    </header>
  );
}

/** The Show room's CUE | LIVE toggle: where your hands and the stage are. A clip
 *  click moves it (a tile's bottom strip cues, its top fires); clicking it flips the
 *  view and the controls without touching the wall (`setAim`) and enters the Show
 *  room from anywhere. Outside it neither half is lit. */
function AimTabs() {
  const route = useStore((s) => s.route);
  const aim = useStore((s) => s.aim);
  const go = (a: 'cue' | 'wall') => {
    const st = useStore.getState();
    st.setAim(a);
    if (st.route !== 'show') st.setRoute('show');
  };
  const tab = (a: 'cue' | 'wall', label: string, title: string) => {
    const on = route === 'show' && aim === a;
    return (
      <button
        onClick={() => go(a)}
        title={title}
        aria-pressed={on}
        className={
          'h-7 w-[60px] flex items-center justify-center gap-1.5 rounded-md text-[11px] font-bold tracking-[0.1em] whitespace-nowrap transition-colors ' +
          (on ? (a === 'wall' ? 'bg-live text-white' : 'bg-design text-black') : 'text-fg3 hover:text-fg')
        }
      >
        {!on && <span className={'w-1.5 h-1.5 rounded-full ' + (a === 'wall' ? 'bg-live/70' : 'bg-design/70')} />}
        {label}
      </button>
    );
  };
  return (
    <>
      {tab('cue', 'CUE', 'CUE: see and edit the draft (the wall + your cues) on the stage. TAKE sends it. The wall doesn’t change (⌘1: the Show room)')}
      {tab('wall', 'LIVE', 'LIVE: see and edit what the wall plays now. Edits here reach the crowd at once (⌘1: the Show room)')}
    </>
  );
}

/** ⚙ — the rooms you don't live in (Align, Debug) and the panel layout:
 *  lock (default on, so nothing moves mid-gig) and reset. */
function SetupMenu() {
  const route = useStore((s) => s.route);
  const setRoute = useStore((s) => s.setRoute);
  const locked = useLayout((s) => s.doc.locked);
  const hasProject = useLayout((s) => s.scenePath != null);
  const anchor = useRef<HTMLButtonElement | null>(null);
  const [open, setOpen] = useState(false);
  const inMenuRoom = MENU_ROUTES.some((r) => r.id === route);
  const showRoom = route === 'show';
  const midi = useMidi((s) => (connected(s) ? `${templateOf(s)?.name ?? s.config?.device} · ${activeMode(s)?.name} mode` : s.config ? 'Controller not connected' : 'No controller mapped yet'));
  const go = (r: Route) => {
    setRoute(r);
    setOpen(false);
  };
  return (
    <>
      <button
        ref={anchor}
        onClick={() => setOpen((o) => !o)}
        title="Setup: Align (⌘3), Debug (⌘4), MIDI controller, panel layout"
        className={
          'h-7 w-7 shrink-0 rounded-md text-[13px] border ' +
          (open || inMenuRoom ? 'bg-raised border-line2 text-fg' : 'border-transparent text-fg3 hover:text-fg hover:bg-raised')
        }
      >
        ⚙
      </button>
      {open && (
        <Popover anchor={anchor.current} onClose={() => setOpen(false)} width={280}>
          <div className="label px-1 pb-1.5">Setup</div>
          <div className="flex flex-col gap-0.5">
            {MENU_ROUTES.map((r) => (
              <MenuRow key={r.id} active={route === r.id} onClick={() => go(r.id)} title={r.label} sub={r.hint} trail={<Kbd>{r.key}</Kbd>} />
            ))}
            <MenuRow
              onClick={() => {
                openSetup();
                setOpen(false);
              }}
              title="Show setup"
              sub="Photos, surface, segmentation, regions — once per show"
            />
          </div>
          <div className="label px-1 pt-3 pb-1.5 mt-2 border-t border-line">MIDI controller</div>
          <div className="flex flex-col gap-0.5">
            <MenuRow
              onClick={() => {
                if (route !== 'show') setRoute('show');
                setMapping(true);
                setOpen(false);
              }}
              title="MIDI setup mode"
              sub="Click a control on screen, then touch the controller"
            />
            <MenuRow
              onClick={() => {
                useMidi.setState({ configOpen: true });
                setOpen(false);
              }}
              title="MIDI mapping…"
              sub={midi}
            />
          </div>
          <div className="label px-1 pt-3 pb-1.5 mt-2 border-t border-line">Panel layout</div>
          <label className="flex items-start gap-2 px-2 py-1 cursor-pointer">
            <input
              type="checkbox"
              checked={locked}
              onChange={(e) => setLayoutLocked(e.target.checked)}
              className="mt-[2px] accent-[rgb(var(--deck))]"
            />
            <span className="min-w-0">
              <span className="block text-[12px] font-medium">Lock layout</span>
              <span className="block text-[10px] text-fg3 leading-snug">
                Unlock to drag panel edges and swap panels by their ⠿ grip. Design and Live share one layout.
                {hasProject ? ' Saved with this project.' : ''}
              </span>
            </span>
          </label>
          <div className="flex items-center gap-1.5 px-2 pt-1.5">
            {showRoom && (
              <Btn size="sm" onClick={() => resetLayout('show')} title="Default sizes and order for Design and Live">
                Reset Design + Live
              </Btn>
            )}
            <Btn size="sm" tone="ghost" onClick={() => resetLayout()} title="Default sizes and order in every room">
              Reset all
            </Btn>
          </div>
        </Popover>
      )}
    </>
  );
}

/** A debug build (`pnpm tauri dev`): React's development build under StrictMode
 *  and an unoptimised shell make the desk slower than a show build, and nothing
 *  else on screen tells the two apart. Returns the explanation, or null on a
 *  show build. Fixed per launch, so read once. */
function useDevBuild(): string | null {
  // The page's half is known at once (Vite's dev server: `tauri dev`, also with
  // `--release`); the shell's half comes from the engine.
  const [debugShell, setDebugShell] = useState(false);
  useEffect(() => {
    engineStatus()
      .then((s) => setDebugShell(s.build === 'debug'))
      .catch(() => {});
  }, []);
  if (!debugShell && !import.meta.env.DEV) return null;
  return (
    'Development build (amber top bar): the desk runs slower than the built app' +
    (debugShell ? '' : ' (the engine is a release build, the desk is not)') +
    '.\nFor a show or a rehearsal, quit and run `wzrd build` in a terminal.'
  );
}

/** "That just froze": one click notes the moment in the app log, with what the
 *  desk's last 15 s looked like (frames, presses, calls, the main thread). It
 *  changes nothing on the wall. Named Lag because Z's FREEZE is a look. */
function LagButton() {
  const [noted, setNoted] = useState(false);
  const mark = () => {
    const s = useStore.getState();
    const fps = s.fps;
    const engine = !fps
      ? 'frame rate unknown'
      : `${Math.round(fps.fps)} fps, ${fps.frame_time_ms.toFixed(1)} ms/frame${fps.presenting === false ? ' (projector window hidden: it paces itself near 30)' : ''}`;
    const where = `room ${s.route}; engine ${engine}`;
    markFreeze(where).then(
      () => {
        setNoted(true);
        setTimeout(() => setNoted(false), 1500);
        s.toast('Lag noted in the log, with the last 15 s of the desk', 'info', { ms: 2500 });
      },
      (e) => s.toast(`Could not note the lag: ${e}`, 'bad')
    );
  };
  return (
    <button
      onClick={mark}
      aria-label="Note a lag"
      title={'Saw the desk freeze or stutter? Click right after.\nIt notes the moment in the log with what the desk was doing, for the next performance pass.\nChanges nothing on the wall.'}
      className={
        'h-7 px-2 shrink-0 flex items-center gap-1 whitespace-nowrap rounded-md text-[11px] font-semibold border ' +
        (noted ? 'border-amber/60 bg-amber/15 text-amber' : 'border-line text-fg3 hover:text-fg hover:bg-raised')
      }
    >
      <span aria-hidden>⚑</span>
      <span className="hidden xl:inline">Lag</span>
    </button>
  );
}

/** Visible reminder while panels can move — one click locks them again. */
function LayoutUnlockedChip() {
  const locked = useLayout((s) => s.doc.locked);
  if (locked) return null;
  return (
    <button
      onClick={() => setLayoutLocked(true)}
      title="Panels can be resized and moved. Click to lock the layout."
      className="h-7 px-2 shrink-0 whitespace-nowrap text-[10px] font-bold tracking-wider rounded-md bg-amber/15 text-amber border border-amber/60 hover:bg-amber/25"
    >
      LAYOUT UNLOCKED · LOCK
    </button>
  );
}

function Tempo() {
  useTelemetryDemand('transport');
  // Primitive selectors: the 30 Hz `transport` frames re-render this only
  // when the beat number (or tempo) changes — the decay within a beat is a
  // CSS opacity animation (`animate-beat`, compositor-only), restarted per
  // beat by keying the lit lamp on the beat number.
  const beat = useStore((s) => Math.floor(s.transport?.live.beats ?? 0));
  const bpm = useStore((s) => s.transport?.live.bpm ?? 120);
  const beatInBar = ((beat % 4) + 4) % 4;
  const beatSec = 60 / Math.max(1, bpm);
  const [editing, setEditing] = useState(false);
  const ref = useRef<HTMLInputElement | null>(null);
  useEffect(() => {
    if (editing) ref.current?.select();
  }, [editing]);

  return (
    <div className="flex items-center gap-1.5 h-8 pl-2 pr-1 rounded-lg bg-bg border border-line shrink-0">
      <div className="flex gap-[3px]" title="Beat clock (live leg) — the bar line is the first lamp">
        {[0, 1, 2, 3].map((i) => {
          const on = i === beatInBar;
          return (
            <span
              key={on ? `b${beat}` : `i${i}`}
              className={'w-2 h-2 rounded-full ' + (i === 0 ? 'bg-live' : 'bg-fg') + (on ? ' animate-beat' : '')}
              style={
                on
                  ? {
                      animationDuration: `${beatSec}s`,
                      boxShadow: `0 0 8px ${i === 0 ? 'rgb(var(--live))' : 'white'}`,
                    }
                  : { opacity: 0.15 }
              }
            />
          );
        })}
      </div>
      {editing ? (
        <input
          ref={ref}
          defaultValue={bpm.toFixed(1)}
          className="num w-14 h-6 bg-panel2 border border-line2 rounded px-1 text-[13px] outline-none"
          onKeyDown={(e) => {
            e.stopPropagation();
            if (e.key === 'Enter') {
              const v = parseFloat((e.target as HTMLInputElement).value);
              if (Number.isFinite(v)) setBpm(v);
              setEditing(false);
            }
            if (e.key === 'Escape') setEditing(false);
          }}
          onBlur={() => setEditing(false)}
        />
      ) : (
        <button
          onDoubleClick={() => setEditing(true)}
          onWheel={(e) => setBpm(bpm + (e.deltaY < 0 ? 1 : -1) * (e.shiftKey ? 0.1 : 1))}
          title="Tempo — double-click to type, scroll to nudge (⇧ fine)"
          className="num w-[52px] text-right text-[14px] font-semibold text-fg"
        >
          {bpm.toFixed(1)}
        </button>
      )}
      <span className="hidden xl:inline text-[9px] text-fg3 font-semibold tracking-wider">BPM</span>
      <button
        onPointerDown={() => tapTempo()}
        title="Tap tempo — tap 3+ times on the beat (Tab)"
        className="h-6 px-2 rounded-md bg-panel2 border border-line2 text-[10px] font-bold tracking-wider text-fg2 hover:text-fg active:bg-deck active:text-black"
      >
        TAP
      </button>
      <button
        onPointerDown={() => resyncBeat()}
        title="Put the bar line here — press on the ONE (`)"
        className="h-6 px-1.5 rounded-md bg-panel2 border border-line2 text-[10px] font-bold tracking-wider text-fg2 hover:text-fg active:bg-live active:text-white"
      >
        1
      </button>
    </div>
  );
}

const METER_PX = 40; // the load meter track's w-[40px]

/** How hard the frame works to hold 60 fps: a bar that fills with the share
 *  of the 16.7 ms budget the busier of GPU / CPU spends (`perf.load`, ~2 s
 *  window), tick = near-worst frame. The gradient is pinned to the track, so
 *  the fill's tip turns amber, then red, as the margin goes. */
function LoadMeter() {
  useTelemetryDemand('perf');
  const perf = useStore((s) => s.perf);
  const load = perf?.load ?? null;
  if (!perf || !load) return null;
  // Moved by transform only: the 500 ms easing reruns at 2 Hz, so animating
  // width/left would lay out every display frame. `at(v)` = v of the track, px.
  const at = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * METER_PX * 100) / 100;
  const gap = METER_PX - at(load.ratio);
  const over = load.ratio >= 1;
  const word =
    load.ratio < 0.6 ? 'easy' : load.ratio < 0.85 ? 'working' : over ? 'over budget — frames drop' : 'tight';
  const ms = (v: number | null | undefined) => (v == null ? '–' : v.toFixed(1));
  const passes = Object.entries(perf.gpu?.passes ?? {})
    .filter(([, p]) => p.p50 >= 0.05)
    .sort((a, b) => b[1].p50 - a[1].p50)
    .slice(0, 3)
    .map(([name, p]) => `  ${name}  ${ms(p.p50)} ms`);
  const title = [
    `Frame load ${Math.round(load.ratio * 100)}% (${word}) of the ${ms(perf.budget_ms)} ms budget at 60 fps`,
    `GPU ${ms(load.gpu_ms)} ms (peak ${ms(load.gpu_peak_ms)}) · CPU ${ms(load.cpu_ms)} ms (peak ${ms(load.cpu_peak_ms)})`,
    ...(passes.length ? ['Heaviest GPU passes (last ~10 s):', ...passes] : []),
    load.gpu_ms == null ? 'GPU timing off — CPU only.' : 'Apple GPUs clock down when idle, so light scenes read high; watch how it moves.',
  ].join('\n');
  return (
    <span className="flex items-center gap-1.5" title={title}>
      <span
        className={
          'relative w-[40px] h-[6px] rounded-full bg-panel2 overflow-hidden ' + (over ? 'ring-1 ring-bad' : '')
        }
      >
        {/* The fill: a track-wide pill slid left so its rounded tip sits at the
            ratio (the track clips the rest); inside it the gradient slides back
            by the same amount on the same easing, so it stays pinned to the track. */}
        <span
          className="absolute inset-0 rounded-full overflow-hidden transition-transform duration-500 ease-out"
          style={{ transform: `translateX(${-gap}px)` }}
        >
          <span
            className="absolute inset-0 transition-transform duration-500 ease-out"
            style={{
              transform: `translateX(${gap}px)`,
              backgroundImage: 'linear-gradient(90deg, rgb(var(--ok)) 0, rgb(var(--ok)) 45%, rgb(var(--amber)) 72%, rgb(var(--bad)) 95%)',
            }}
          />
        </span>
        <span
          className="absolute inset-y-0 left-0 w-[2px] -ml-px bg-fg/80 transition-transform duration-500 ease-out"
          style={{ transform: `translateX(${at(load.peak)}px)` }}
        />
      </span>
      <span className={'hidden xl:inline num w-[26px] text-right text-[10px] ' + (over ? 'text-bad' : 'text-fg3')}>
        {Math.round(load.ratio * 100)}%
      </span>
    </span>
  );
}

function Health() {
  const fps = useStore((s) => s.fps);
  const running = useStore((s) => s.engineRunning);
  const engineError = useStore((s) => s.engineError);
  const fpsTone = !fps ? 'off' : fps.presenting === false ? 'info' : fps.fps > 55 ? 'ok' : fps.fps > 40 ? 'warn' : 'bad';
  return (
    <div className="flex items-center h-8 rounded-lg bg-bg border border-line divide-x divide-line shrink-0">
      <AudioLamp />
      <LedLamp />
      <MidiLamp />
      <div
        className="flex items-center gap-1.5 px-2 xl:px-2.5 h-full text-[11px] text-fg2"
        title={
          fps?.presenting === false
            ? 'Projector window hidden — engine self-paces offscreen (about 30 Hz) by design; the preview stays live.'
            : `Projector frame rate · ${fps?.frame_time_ms.toFixed(1) ?? '–'} ms/frame`
        }
      >
        <Dot tone={fpsTone} />
        <span className="num w-[18px] text-right">{fps ? Math.round(fps.fps) : '–'}</span>
        <span className="hidden xl:inline text-fg3 text-[10px]">FPS</span>
        <LoadMeter />
      </div>
      {/* The engine starts with the app: its lamp shows only when it is down. */}
      {running === false && (
        <button
          onClick={() => restartEngine()}
          className="flex items-center gap-1.5 px-2.5 h-full text-[11px] text-bad font-semibold hover:bg-bad/15 rounded-r-lg"
          title={`Engine down${engineError ? ': ' + engineError : ''}\nClick to restart it on this project`}
        >
          <Dot tone="bad" />
          Engine ↻
        </button>
      )}
    </div>
  );
}

export function HelpOverlay() {
  const show = useStore((s) => s.showHelp);
  const setShow = useStore((s) => s.setShowHelp);
  if (!show) return null;
  const rows: [string, string][] = [
    ['T', 'TAKE — fade every cue onto the wall (on the bar)'],
    ['⇧T', 'CLEAR — drop every cue: the draft is the wall again (Undo in the toast)'],
    ['B', 'Blackout / restore'],
    ['F (hold)', 'Flash — full blast while held'],
    ['Z', 'Freeze all motion / thaw'],
    ['Tab', 'Tap tempo'],
    ['`', 'Bar line here (resync)'],
    ['← →', 'Walk the row’s tiles, cueing each on the stage'],
    ['Enter', 'Fire the tile under the cursor on the wall'],
    ['P', 'Update the cursor tile’s thumbnail: this frame of its layer, alone (also on its right-click)'],
    ['U', 'Update the thumbnail of the tile the aimed row plays now (wall first, else the draft)'],
    ['⌫', 'Cut the cursor’s tile from the deck (after a click on the deck; Undo in the toast)'],
    ['↑ ↓', 'Previous / next row (aims its layer)'],
    ['1 – 9', 'Fire slot N of the row'],
    ['⌥1 – ⌥9', 'Cue slot N of the row'],
    ['M', 'Stop the aimed row on its leg (■: fades out over the CLIP master)'],
    ['[ ]', 'Aimed layer opacity down / up'],
    ['Esc', 'Close help · drop the deck selection · let the stage follow again · deselect'],
    ['⌘0 ⌘1', 'Studio · Show'],
    ['⌘3 ⌘4', 'Align · Debug (in the ⚙ menu)'],
    ['⌘S', 'Save the draft (bakes dial pins into scene.json)'],
    ['⇧/⌘-click', 'Deck clips: add to / remove from the selection'],
    ['⌘A', 'Select every clip in the deck (after a click on the deck)'],
    ['⌘C ⌘X ⌘V', 'Copy / cut / paste clips (into any deck, after the last clicked one)'],
    ['⌘⌫', 'Remove the selected clips from the deck (Undo in the toast)'],
  ];
  return (
    <div className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center animate-in" onClick={() => setShow(false)}>
      <div className="w-[460px] rounded-xl border border-line2 bg-panel shadow-2xl p-5" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center mb-3">
          <div className="text-[14px] font-semibold">Keyboard</div>
          <div className="flex-1" />
          <Kbd>esc</Kbd>
        </div>
        <div className="grid grid-cols-[110px_1fr] gap-y-1.5 text-[12px]">
          {rows.map(([k, v]) => (
            <div key={k} className="contents">
              <div className="num text-fg">{k}</div>
              <div className="text-fg2">{v}</div>
            </div>
          ))}
        </div>
        <div className="mt-4 text-[11px] text-fg3 leading-snug">
          Faders: press to jump, ⇧-drag for fine, double-click to reset, scroll to nudge.
        </div>
      </div>
    </div>
  );
}

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const drop = useStore((s) => s.dropToast);
  return (
    // Above modals + the lightbox (ui/media), so an Undo toast stays reachable.
    <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-[90] flex flex-col items-center gap-2 pointer-events-none">
      {toasts.map((t) => (
        <div
          key={t.id}
          onClick={() => drop(t.id)}
          className={
            'pointer-events-auto max-w-[560px] rounded-lg border px-3 py-2 text-[12px] shadow-xl animate-in bg-raised ' +
            (t.tone === 'bad'
              ? 'border-bad/70 text-fg'
              : t.tone === 'warn'
              ? 'border-amber/70 text-fg'
              : t.tone === 'ok'
              ? 'border-ok/60 text-fg'
              : 'border-line2 text-fg')
          }
        >
          {t.text}
          {t.action && (
            <button
              className="ml-3 px-2 py-[1px] rounded border border-line2 text-fg hover:bg-panel2 font-medium"
              onClick={(e) => {
                e.stopPropagation();
                drop(t.id);
                t.action!.run();
              }}
            >
              {t.action.label}
            </button>
          )}
        </div>
      ))}
    </div>
  );
}
