// The curated shader cards, one component for two tabs. `kind` says which: "effects" (shaders
// that change a clip) or "generators" (shaders that make their own picture; both tabs of `PickerPopover.tsx`). What a shader
// declares decides its tab (`needsClip`), so nothing files it by hand. Structured: a "New" section (shaders
// no group lists yet — where agent-authored ones land), the operator's
// named, foldable groups, then the unfiled built-ins. Right-click a card for
// Rename / Update thumbnail / Make current settings default / Move to / Delete, a group header for Rename /
// Delete. Cards drag within and between sections, onto "+ Group" to start one, or
// onto a deck row to put them on that target (the same as clicking the row, then
// the card; `actions.ts::dropEffectOnRow`). A group's header drags to reorder groups.
// One library for every show. State + disk: state/effectLibrary.ts.

import { useCallback, useEffect, useRef, useState } from 'react';
import { needsClip as effectNeedsClip, prettify } from '../state/scene';
import { useStore, type CostBand } from '../state/store';
import {
  createEffectGroup,
  deleteEffect,
  deleteEffectGroup,
  displayName,
  groupOf,
  layerFor,
  makeSettingsDefault,
  moveEffect,
  moveEffectGroup,
  renameEffect,
  renameEffectGroup,
  toggleEffectGroup,
  updateThumbnail,
  useAgentGroupsPoll,
  useEffectLibrary,
  refreshCosts,
} from '../state/effectLibrary';
import { searchEffects } from '../state/effectSearch';
import { AGENT_REF_LABEL, AGENT_REF_TITLE, copyEffectRef } from '../ui/agentRef';
import { ContextMenu, type MenuItem } from '../ui/ContextMenu';
import { EFFECT_DRAG, EFFECT_GROUP_DRAG, startPathDrag, usePathDrop } from '../ui/media/pathDrag';
import { Btn, RenameField } from '../ui/primitives';
import { isDial } from './dialRules';
import type { PickKind } from './PickerPopover';

type Section = { id: string; name: string; effects: string[]; collapsed: boolean; fixed: boolean; accent?: boolean; agent?: boolean };
type Menu = { x: number; y: number; items: MenuItem[] };

export function EffectPicker({
  current,
  onPick,
  kind = 'effects',
}: {
  current: string | null;
  onPick: (name: string) => void;
  kind?: PickKind;
}) {
  const catalog = useStore((s) => s.catalog);
  const doc = useEffectLibrary((s) => s.doc);
  const agentGroups = useEffectLibrary((s) => s.agentGroups);
  useAgentGroupsPoll();
  const thumbs = useEffectLibrary((s) => s.thumbs);
  const [menu, setMenu] = useState<Menu | null>(null);
  const [renamingGroup, setRenamingGroup] = useState<string | null>(null);
  const [renamingEffect, setRenamingEffect] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  // Opening the picker (or switching its tab) puts the cursor in the search box, so typing filters at once.
  // preventScroll: the popover mounts off-screen and restores its own scroll.
  const searchBox = useRef<HTMLInputElement>(null);
  useEffect(() => searchBox.current?.focus({ preventScroll: true }), [kind]);
  const closeMenu = useCallback(() => setMenu(null), []);
  const needsClip = (name: string) => effectNeedsClip(catalog[name]);
  const generators = kind === 'generators';
  const noun = generators ? 'generator' : 'effect';
  // On the Effects tab, a layer already running a generator keeps its card, so it can be seen and turned off.
  // The built-in `videoClip` gets no card: it is "no effect", what a clip plays through by default and
  // what clicking the active card falls back to.
  const shown = (name: string) => name !== 'videoClip' && (generators ? !needsClip(name) : needsClip(name) || name === current);

  // Effects get measured in the background, so catch their cost cues as they land.
  const unmeasured = Object.values(catalog).some((e) => e.kind === 'user' && !e.costBand);
  useEffect(() => {
    if (!unmeasured) return;
    const timer = setInterval(() => void refreshCosts().catch(() => {}), 4000);
    return () => clearInterval(timer);
  }, [unmeasured]);

  const operatorFiled = new Set(doc?.groups.flatMap((g) => g.effects) ?? []);
  // The operator's filing wins: an effect they put in one of their groups leaves the agent's section.
  const agentSections = agentGroups
    .map((g, i) => ({ id: `agent-${i}`, name: g.name, effects: g.effects.filter((n) => catalog[n] && shown(n) && !operatorFiled.has(n)), collapsed: false, fixed: true, agent: true }))
    .filter((g) => g.effects.length > 0);
  const filed = new Set([...operatorFiled, ...agentSections.flatMap((g) => g.effects)]);
  const unfiled = (kind: 'user' | 'builtin') =>
    Object.keys(catalog)
      .filter((n) => catalog[n].kind === kind && !filed.has(n) && shown(n))
      .sort((a, b) => displayName(a).localeCompare(displayName(b)));
  const sections: Section[] = [
    { id: generators ? 'gen-new' : 'new', name: 'New', effects: unfiled('user'), collapsed: !!(generators ? doc?.genNewCollapsed : doc?.newCollapsed), fixed: true, accent: true },
    // Groups aren't typed: one shows on a tab if it holds a card of that tab, or nothing yet.
    ...(doc?.groups ?? [])
      .map((g) => ({
        id: g.id,
        name: g.name,
        effects: g.effects.filter((n) => catalog[n] && shown(n)),
        collapsed: !!g.collapsed,
        fixed: false,
        hidden: g.effects.length > 0 && !g.effects.some((n) => catalog[n] && shown(n)),
      }))
      .filter((g) => !g.hidden),
    ...agentSections,
    { id: generators ? 'gen-builtin' : 'builtin', name: 'Built-in', effects: unfiled('builtin'), collapsed: !!(generators ? doc?.genBuiltinCollapsed : doc?.builtinCollapsed), fixed: true },
  ].filter((s) => !s.fixed || s.effects.length > 0);
  // The reference a dropped group is put in front of must be a group of the doc, shown or not.
  const groupOrder = doc?.groups.map((g) => g.id) ?? [];

  const searching = query.trim().length > 0;
  const hits = searching
    ? searchEffects(
        query,
        sections.flatMap((s) =>
          s.effects.map((name) => {
            const inputs = catalog[name]?.inputs ?? [];
            return {
              name,
              label: displayName(name),
              section: s.name,
              dials: inputs.filter(isDial).map((i) => i.name),
              description: [catalog[name]?.brief, catalog[name]?.description].filter(Boolean).join(' '),
              needsClip: needsClip(name),
            };
          }),
        ),
      )
    : [];

  function newGroupWith(name?: string) {
    setQuery(''); // the new group's name field lives in the sections view
    const id = createEffectGroup();
    if (name) moveEffect(name, id);
    setRenamingGroup(id);
  }

  function cardMenu(e: React.MouseEvent, name: string) {
    e.preventDefault();
    const user = catalog[name]?.kind === 'user';
    const at = groupOf(doc, name);
    const items: MenuItem[] = [{ label: AGENT_REF_LABEL, title: AGENT_REF_TITLE, onClick: () => void copyEffectRef(name) }];
    if (user) {
      items.push(
        { label: 'Rename', onClick: () => setRenamingEffect(name) },
        {
          label: 'Update thumbnail',
          title: 'Snapshot of the layer showing this effect right now — its light alone, no surface photo',
          onClick: () => void updateThumbnail(name).then((ok) => ok && useStore.getState().toast('Thumbnail updated', 'ok')),
        },
      );
    }
    const onLayer = !!layerFor(name);
    items.push(
      {
        label: 'Make current settings default',
        disabled: !user || !onLayer,
        title: !user
          ? 'Built-in effects have no file to save defaults into'
          : onLayer
            ? 'New layers start this effect at the dials it has right now, in every show'
            : 'Put this effect on a layer first: the defaults are that layer\'s dials',
        onClick: () => void makeSettingsDefault(name),
      },
      'separator'
    );
    items.push({ heading: 'Move to' });
    for (const g of sections.filter((s) => !s.fixed)) items.push({ label: g.name, checked: at === g.id, onClick: () => moveEffect(name, g.id) });
    if (at) items.push({ label: user ? 'New (unsorted)' : 'Built-in', onClick: () => moveEffect(name, null) });
    items.push({ label: 'New group…', onClick: () => newGroupWith(name) });
    if (user) items.push('separator', { label: 'Delete from WZRD…', danger: true, onClick: () => void deleteEffect(name) });
    setMenu({ x: e.clientX, y: e.clientY, items });
  }

  function headerMenu(e: React.MouseEvent, s: Section) {
    e.preventDefault();
    if (s.fixed) return;
    setMenu({
      x: e.clientX,
      y: e.clientY,
      items: [
        { label: 'Rename group', onClick: () => setRenamingGroup(s.id) },
        {
          label: 'Delete group',
          danger: true,
          title: 'Its shaders move back to New',
          onClick: () => deleteEffectGroup(s.id),
        },
      ],
    });
  }

  const card = (name: string) => (
    <EffectCard
      key={name}
      name={name}
      description={hoverText(catalog[name])}
      dials={catalog[name]?.inputs.filter(isDial).length ?? 0}
      needsClip={needsClip(name)}
      thumb={thumbs[name]}
      costBand={catalog[name]?.costBand}
      costMs={catalog[name]?.costMs}
      active={current === name}
      clickHint={
        // `current` is what the card being replaced runs (the FX stack's Replace…):
        // picking it again keeps it as it is.
        current === name ? 'Running here · ' : generators ? 'Click: play on the picked row · drag onto a row to add it there · ' : ''
      }
      renaming={renamingEffect === name}
      onPick={() => onPick(name)}
      onMenu={(e) => cardMenu(e, name)}
      onRenamed={(v) => {
        setRenamingEffect(null);
        if (v) renameEffect(name, v);
      }}
    />
  );

  return (
    <div className="flex flex-col gap-2">
      {/* Sticky: the picker scrolls inside its popover. Pulled over the scroller's top padding so cards can't peek above it. */}
      <div className="sticky -top-2 z-10 -mt-2 flex items-center gap-1.5 bg-panel pb-1 pt-2">
        <div className="relative min-w-0 flex-1">
          <input
            ref={searchBox}
            value={query}
            spellCheck={false}
            autoCorrect="off"
            autoCapitalize="off"
            placeholder="Search name, look, dial…"
            aria-label={`Search ${noun}s`}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape' && query) {
                e.stopPropagation();
                setQuery('');
              }
              // Enter takes the best hit, but never toggles the running effect off.
              if (e.key === 'Enter' && hits[0] && hits[0] !== current) onPick(hits[0]);
            }}
            className="h-6 w-full rounded border border-line bg-panel2 pl-1.5 pr-5 text-[11px] outline-none placeholder:text-fg4 focus:border-line2"
          />
          {query && (
            <button
              type="button"
              aria-label="Clear search"
              title="Clear (Esc)"
              onClick={() => setQuery('')}
              className="absolute right-1 top-1/2 -translate-y-1/2 px-0.5 text-[11px] leading-none text-fg3 hover:text-fg"
            >
              ×
            </button>
          )}
        </div>
        <NewGroupButton onNew={newGroupWith} noun={noun} />
      </div>
      {searching && (
        <div className="grid grid-cols-2 gap-1.5 pb-1">
          {hits.map(card)}
          {hits.length === 0 && (
            <div className="col-span-2 rounded-md border border-dashed border-line px-2 py-2 text-[10px] text-fg4">
              No {noun} matches “{query.trim()}”
            </div>
          )}
        </div>
      )}
      {!searching && sections.map((s) => (
        <SectionDrop key={s.id} section={s} groupOrder={groupOrder}>
          <div
            className="group flex items-center gap-1.5 h-6 cursor-pointer select-none"
            onPointerDown={(e) => {
              if (s.fixed || renamingGroup === s.id) return;
              startPathDrag(e, () => ({ paths: [EFFECT_GROUP_DRAG + s.id], thumb: null, label: s.name }));
            }}
            onClick={() => renamingGroup !== s.id && toggleEffectGroup(s.id)}
            onContextMenu={(e) => headerMenu(e, s)}
            onDoubleClick={() => !s.fixed && setRenamingGroup(s.id)}
            title={s.fixed ? undefined : 'Click to fold · drag to reorder · double-click or right-click to rename'}
          >
            <span className="w-3 text-[9px] text-fg3">{s.collapsed ? '▶' : '▼'}</span>
            {renamingGroup === s.id ? (
              <RenameField
                value={s.name}
                onDone={(v) => {
                  if (v) renameEffectGroup(s.id, v);
                  setRenamingGroup(null);
                }}
                className="w-full text-[11px] font-semibold"
              />
            ) : (
              <span className={'text-[11px] font-semibold truncate ' + (s.accent ? 'text-design' : 'text-fg2')}>
                {s.agent && <span className="mr-1 rounded-sm border border-line2 px-1 text-[9px] font-normal text-fg3" title="Filed by an agent: drag a card into one of your groups to keep it there">agent</span>}
                {s.name}
              </span>
            )}
            <span className="text-[10px] text-fg4">{s.effects.length}</span>
            {s.collapsed && current && s.effects.includes(current) && (
              <span className="h-1.5 w-1.5 rounded-full bg-design" title={`${displayName(current)} is in here`} />
            )}
          </div>
          {!s.collapsed && (
            <div className="grid grid-cols-2 gap-1.5 pb-1">
              {s.effects.map(card)}
              {s.effects.length === 0 && (
                <div className="col-span-2 rounded-md border border-dashed border-line px-2 py-2 text-[10px] text-fg4">
                  Empty — drag a{generators ? ' generator' : 'n effect'} here, or right-click one → Move to
                </div>
              )}
            </div>
          )}
        </SectionDrop>
      ))}
      {menu && <ContextMenu x={menu.x} y={menu.y} items={menu.items} onClose={closeMenu} />}
    </div>
  );
}

/** "+ Group": click for an empty group, or drop a card on it to start one with that card. */
function NewGroupButton({ onNew, noun }: { onNew: (name?: string) => void; noun: string }) {
  const { dropProps, hovering } = usePathDrop(
    (paths) => onNew(paths[0].slice(EFFECT_DRAG.length)),
    (paths) => paths.filter((p) => p.startsWith(EFFECT_DRAG))
  );
  return (
    <div {...dropProps} className={'shrink-0 rounded ' + (hovering ? 'ring-1 ring-design bg-design/10' : '')}>
      <Btn size="xs" tone="ghost" onClick={() => onNew()} title={`New group. Or drop a ${noun} here to start a group with it`}>
        + Group
      </Btn>
    </div>
  );
}

type DropMark = { left: number; top: number; width: number; height: number };

/** The card a drop at (x, y) lands in front of (null = after the last), and where to draw that. */
function cardSlot(box: HTMLElement, x: number, y: number): { before: string | null; mark: DropMark | null } {
  const cards = [...box.querySelectorAll<HTMLElement>('[data-fx]')];
  const origin = box.getBoundingClientRect();
  const bar = (r: DOMRect, side: 'left' | 'right'): DropMark => ({
    left: (side === 'left' ? r.left - 3 : r.right + 1) - origin.left,
    top: r.top - origin.top,
    width: 2,
    height: r.height,
  });
  for (const card of cards) {
    const r = card.getBoundingClientRect();
    if (y < r.top || (y <= r.bottom && x < r.left + r.width / 2)) {
      return { before: card.dataset.fx ?? null, mark: bar(r, 'left') };
    }
  }
  const lastCard = cards[cards.length - 1];
  return { before: null, mark: lastCard ? bar(lastCard.getBoundingClientRect(), 'right') : null };
}

/** A picker section: an effect card dropped here is filed in it, at the cursor;
 *  a group's header dropped here puts that group above or below this one. */
function SectionDrop({ section, groupOrder, children }: { section: Section; groupOrder: string[]; children: React.ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const [mark, setMark] = useState<DropMark | null>(null);
  const isGroup = (p: string) => p.startsWith(EFFECT_GROUP_DRAG);
  const below = (y: number) => {
    const r = box.current!.getBoundingClientRect();
    return y > r.top + r.height / 2;
  };
  const { dropProps, hovering } = usePathDrop(
    (paths, at) => {
      setMark(null);
      if (isGroup(paths[0])) {
        const next = below(at.y) ? groupOrder[groupOrder.indexOf(section.id) + 1] ?? null : section.id;
        moveEffectGroup(paths[0].slice(EFFECT_GROUP_DRAG.length), next);
        return;
      }
      // Fixed sections are sorted by name, and a folded one shows no cards to aim at.
      const before = section.fixed || section.collapsed ? null : cardSlot(box.current!, at.x, at.y).before;
      moveEffect(paths[0].slice(EFFECT_DRAG.length), section.fixed ? null : section.id, before);
    },
    (paths) =>
      paths.filter((p) =>
        isGroup(p) ? !section.fixed && p !== EFFECT_GROUP_DRAG + section.id : p.startsWith(EFFECT_DRAG)
      ),
    (paths, at) => {
      const el = box.current;
      if (!el) return;
      if (isGroup(paths[0])) {
        setMark({ left: 0, top: below(at.y) ? el.offsetHeight : -2, width: el.offsetWidth, height: 2 });
      } else {
        setMark(section.fixed || section.collapsed ? null : cardSlot(el, at.x, at.y).mark);
      }
    }
  );
  return (
    <div ref={box} {...dropProps} className={'relative rounded-md ' + (hovering ? 'ring-1 ring-design bg-design/5' : '')}>
      {children}
      {hovering && mark && <div className="absolute z-[5] rounded-sm bg-design pointer-events-none" style={mark} />}
    </div>
  );
}

/** The hover's lead: the one-line brief, then the descriptor's paragraph. */
const hoverText = (e?: { brief?: string; description?: string }) =>
  [e?.brief, e?.description].filter(Boolean).join('\n\n') || undefined;

function EffectCard({
  name,
  description,
  dials,
  needsClip,
  thumb,
  costBand,
  costMs,
  active,
  clickHint,
  renaming,
  onPick,
  onMenu,
  onRenamed,
}: {
  name: string;
  description?: string;
  dials: number;
  needsClip: boolean;
  thumb?: string;
  costBand?: CostBand;
  costMs?: number;
  active: boolean;
  clickHint: string;
  renaming: boolean;
  onPick: () => void;
  onMenu: (e: React.MouseEvent) => void;
  onRenamed: (v: string | null) => void;
}) {
  return (
    <div
      role="button"
      tabIndex={0}
      data-fx={name}
      onPointerDown={(e) => {
        if (renaming) return;
        startPathDrag(e, () => ({ paths: [EFFECT_DRAG + name], thumb: null, url: thumb, label: displayName(name) }));
      }}
      onClick={() => !renaming && onPick()}
      onKeyDown={(e) => !renaming && (e.key === 'Enter' || e.key === ' ') && onPick()}
      onContextMenu={onMenu}
      title={(description ? description + '\n\n' : '') + (displayName(name) === prettify(name) ? '' : `Id: ${name}\n`) + clickHint + 'Right-click: copy for agent, rename, thumbnail, defaults, move, delete'}
      className={
        'h-12 rounded-md border pl-1 pr-2 text-left flex items-center gap-2 cursor-pointer min-w-0 select-none ' +
        (active ? 'border-design bg-design/10' : 'border-line bg-panel2 hover:border-line2')
      }
    >
      {thumb ? (
        <img src={thumb} alt="" draggable={false} className="h-10 w-10 shrink-0 rounded object-cover bg-black" />
      ) : (
        <div className="h-10 w-10 shrink-0 rounded bg-black/60 border border-line" />
      )}
      <div className="flex min-w-0 flex-1 flex-col justify-center">
        {renaming ? (
          <RenameField value={displayName(name)} onDone={onRenamed} className="w-full text-[12px] font-medium" />
        ) : (
          <span className="flex items-center gap-1 min-w-0">
            <CostDot band={costBand} ms={costMs} />
            <span className="text-[12px] font-medium truncate">{displayName(name)}</span>
          </span>
        )}
        <span className="text-[9px] text-fg3 truncate" title={needsClip ? 'Processes a clip: shows nothing without one' : undefined}>
          {needsClip && 'needs clip · '}
          {dials} dial{dials === 1 ? '' : 's'}
        </span>
      </div>
    </div>
  );
}

const COST_CUES: Record<CostBand, { dot: string; word: string }> = {
  green: { dot: 'bg-emerald-400', word: 'Light' },
  yellow: { dot: 'bg-amber-300', word: 'Medium' },
  orange: { dot: 'bg-orange-700', word: 'Heavy' },
  red: { dot: 'bg-red-500', word: 'Too heavy to load' },
};

/** This effect's GPU cost, judged alone: weigh it against the live fps. */
function CostDot({ band, ms }: { band?: CostBand; ms?: number }) {
  if (!band) {
    return <span className="h-1.5 w-1.5 shrink-0 rounded-full border border-line2" title="GPU cost not measured yet" />;
  }
  const cue = COST_CUES[band];
  const cost = ms == null ? '' : `: about ${ms.toFixed(1)} ms per frame at full canvas with dials at max`;
  return <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${cue.dot}`} title={`${cue.word} on the GPU${cost}`} />;
}
