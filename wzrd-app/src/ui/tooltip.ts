// The app's hover text: every `title` attribute shows as a styled tip after the
// pointer rests 1 s on its element. Plain DOM, installed once at boot, so components
// keep writing `title=` (one way to give anything a tip) and nothing re-renders.
//
// WebKit's native title tooltip is suppressed by moving the attribute aside while the
// element is hovered (`data-tip`) and putting it back on leave, so React's view of the
// DOM holds between hovers. A title React writes during the hover (TAKE computes its
// list on pointer-enter) is caught by a MutationObserver before the native tip fires.
// A press, scroll, key or wheel hides the tip until the pointer moves to another element.

const DELAY_MS = 1000;
const GAP = 6;

let tip: HTMLDivElement | null = null;
let target: HTMLElement | null = null;
let timer: number | undefined;
let pressed = false;

function stash(el: HTMLElement) {
  const t = el.getAttribute('title');
  if (t == null) return;
  el.removeAttribute('title');
  if (t) el.dataset.tip = t;
  else delete el.dataset.tip;
  if (tip?.isConnected && el === target) tip.textContent = t;
}

const watcher = new MutationObserver(() => target && stash(target));

function tipEl(): HTMLDivElement {
  if (tip) return tip;
  tip = document.createElement('div');
  tip.setAttribute('role', 'tooltip');
  Object.assign(tip.style, {
    position: 'fixed',
    zIndex: '2147483647',
    pointerEvents: 'none',
    maxWidth: '340px',
    padding: '5px 8px',
    borderRadius: '6px',
    border: '1px solid rgb(var(--line))',
    background: 'rgb(var(--raised))',
    color: 'rgb(var(--fg))',
    fontSize: '11px',
    lineHeight: '1.4',
    whiteSpace: 'pre-line',
    boxShadow: '0 6px 20px rgb(0 0 0 / 0.5)',
  } satisfies Partial<CSSStyleDeclaration>);
  return tip;
}

function show() {
  const el = target;
  const text = el?.dataset.tip;
  if (!el || !text || !el.isConnected || pressed) return;
  const t = tipEl();
  t.textContent = text;
  document.body.appendChild(t);
  // Below the element, flipped above when it would leave the window; clamped sideways.
  const r = el.getBoundingClientRect();
  const w = t.offsetWidth;
  const h = t.offsetHeight;
  const below = r.bottom + GAP;
  const top = below + h <= window.innerHeight - 4 ? below : Math.max(4, r.top - GAP - h);
  const left = Math.min(Math.max(4, r.left), window.innerWidth - w - 4);
  t.style.top = `${top}px`;
  t.style.left = `${left}px`;
}

function hide() {
  window.clearTimeout(timer);
  tip?.remove();
}

function leave() {
  hide();
  watcher.disconnect();
  const el = target;
  target = null;
  pressed = false;
  // Hand the title back unless React wrote a new one meanwhile.
  if (el && el.dataset.tip != null && !el.hasAttribute('title')) {
    el.setAttribute('title', el.dataset.tip);
    delete el.dataset.tip;
  }
}

function onOver(e: PointerEvent) {
  const el = (e.target as Element | null)?.closest?.<HTMLElement>('[title],[data-tip]') ?? null;
  if (el === target) return;
  leave();
  if (!el) return;
  target = el;
  stash(el);
  watcher.observe(el, { attributes: true, attributeFilter: ['title'] });
  timer = window.setTimeout(show, DELAY_MS);
}

function onPress() {
  pressed = true;
  hide();
}

let installed = false;
export function installTooltips() {
  if (installed) return;
  installed = true;
  document.addEventListener('pointerover', onOver, true);
  // The pointer leaving the window: an `out` with nowhere to go.
  document.addEventListener('pointerout', (e) => e.relatedTarget == null && leave(), true);
  for (const ev of ['pointerdown', 'keydown', 'wheel', 'scroll'] as const) document.addEventListener(ev, onPress, true);
  window.addEventListener('blur', leave);
}
