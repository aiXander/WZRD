// The inspector's effect cards — effects that change a clip; shaders that make
// their own picture are generators and live in the deck (`needsClip`). Structured: a "New" section (project effects
// no group lists yet — where agent-authored shaders land), the operator's
// named, foldable groups, then the unfiled built-ins. Right-click a card for
// Rename / Update thumbnail / Make current settings default / Move to / Delete, a group header for Rename /
// Delete; cards drag onto a section to file them, or onto a deck row to put them
// on that target (the same as clicking the row, then the card; Prepare's
// `dropEffect`). State + disk: state/effectLibrary.ts.

import { useCallback, useEffect, useState } from 'react';
import { needsClip as effectNeedsClip, prettify } from '../state/scene';
import { useStore, type CostBand } from '../state/store';
import {
  createGroup,
  deleteEffect,
  deleteGroup,
  groupOf,
  layerFor,
  makeSettingsDefault,
  moveEffect,
  renameEffect,
  renameGroup,
  toggleGroup,
  updateThumbnail,
  useEffectLibrary,
  refreshCosts,
} from '../state/effectLibrary';
import { searchEffects } from '../state/effectSearch';
import { ContextMenu, type MenuItem } from '../ui/ContextMenu';
import { EFFECT_DRAG, startPathDrag, usePathDrop } from '../ui/media/pathDrag';
import { Btn } from '../ui/primitives';

type Section = { id: string; name: string; effects: string[]; collapsed: boolean; fixed: boolean; accent?: boolean };
type Menu = { x: number; y: number; items: MenuItem[] };

export function EffectPicker({ current, onPick }: { current: string | null; onPick: (name: string) => void }) {
  const catalog = useStore((s) => s.catalog);
  const doc = useEffectLibrary((s) => s.doc);
  const thumbs = useEffectLibrary((s) => s.thumbs);
  const [menu, setMenu] = useState<Menu | null>(null);
  const [renamingGroup, setRenamingGroup] = useState<string | null>(null);
  const [renamingEffect, setRenamingEffect] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const closeMenu = useCallback(() => setMenu(null), []);
  const needsClip = (name: string) => effectNeedsClip(catalog[name]);
  // A layer already running a generator keeps its card, so it can be seen and turned off.
  const shown = (name: string) => needsClip(name) || name === current;

  // Effects get measured in the background, so catch their cost cues as they land.
  const unmeasured = Object.values(catalog).some((e) => e.kind === 'user' && !e.costBand);
  useEffect(() => {
    if (!unmeasured) return;
    const timer = setInterval(() => void refreshCosts().catch(() => {}), 4000);
    return () => clearInterval(timer);
  }, [unmeasured]);

  const filed = new Set(doc?.groups.flatMap((g) => g.effects) ?? []);
  const unfiled = (kind: 'user' | 'builtin') =>
    Object.keys(catalog)
      .filter((n) => catalog[n].kind === kind && !filed.has(n) && shown(n))
      .sort((a, b) => a.localeCompare(b));
  const sections: Section[] = [
    { id: 'new', name: 'New', effects: unfiled('user'), collapsed: !!doc?.newCollapsed, fixed: true, accent: true },
    ...(doc?.groups ?? []).map((g) => ({
      id: g.id,
      name: g.name,
      effects: g.effects.filter((n) => catalog[n] && shown(n)),
      collapsed: !!g.collapsed,
      fixed: false,
    })),
    { id: 'builtin', name: 'Built-in', effects: unfiled('builtin'), collapsed: !!doc?.builtinCollapsed, fixed: true },
  ].filter((s) => !s.fixed || s.effects.length > 0);

  const searching = query.trim().length > 0;
  const hits = searching
    ? searchEffects(
        query,
        sections.flatMap((s) =>
          s.effects.map((name) => {
            const inputs = catalog[name]?.inputs ?? [];
            return {
              name,
              section: s.name,
              dials: inputs.filter((i) => i.type !== 'image').map((i) => i.name),
              description: catalog[name]?.description,
              needsClip: needsClip(name),
            };
          }),
        ),
      )
    : [];

  function newGroupWith(name?: string) {
    setQuery(''); // the new group's name field lives in the sections view
    const id = createGroup();
    if (name) moveEffect(name, id);
    setRenamingGroup(id);
  }

  function cardMenu(e: React.MouseEvent, name: string) {
    e.preventDefault();
    const user = catalog[name]?.kind === 'user';
    const at = groupOf(doc, name);
    const items: MenuItem[] = [];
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
          ? 'Built-in effects have no file in this show to save defaults into'
          : onLayer
            ? 'New layers start this effect at the dials it has right now (this show only)'
            : 'Put this effect on a layer first: the defaults are that layer\'s dials',
        onClick: () => void makeSettingsDefault(name),
      },
      'separator'
    );
    items.push({ heading: 'Move to' });
    for (const g of doc?.groups ?? []) items.push({ label: g.name, checked: at === g.id, onClick: () => moveEffect(name, g.id) });
    if (at) items.push({ label: user ? 'New (unsorted)' : 'Built-in', onClick: () => moveEffect(name, null) });
    items.push({ label: 'New group…', onClick: () => newGroupWith(name) });
    if (user) items.push('separator', { label: 'Delete', danger: true, onClick: () => void deleteEffect(name) });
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
          title: 'Its effects move back to New',
          onClick: () => deleteGroup(s.id),
        },
      ],
    });
  }

  const card = (name: string) => (
    <EffectCard
      key={name}
      name={name}
      description={catalog[name]?.description}
      dials={catalog[name]?.inputs.filter((i) => i.type !== 'image').length ?? 0}
      needsClip={needsClip(name)}
      thumb={thumbs[name]}
      costBand={catalog[name]?.costBand}
      costMs={catalog[name]?.costMs}
      active={current === name}
      renaming={renamingEffect === name}
      onPick={() => onPick(name)}
      onMenu={(e) => cardMenu(e, name)}
      onRenamed={(v) => {
        setRenamingEffect(null);
        if (v) void renameEffect(name, v);
      }}
    />
  );

  return (
    <div className="flex flex-col gap-2">
      {/* Sticky: the picker scrolls inside the inspector. Pulled over the scroller's top padding so cards can't peek above it. */}
      <div className="sticky -top-2 z-10 -mt-2 flex items-center gap-1.5 bg-panel pb-1 pt-2">
        <div className="label">Effect</div>
        <div className="relative min-w-0 flex-1">
          <input
            value={query}
            spellCheck={false}
            autoCorrect="off"
            autoCapitalize="off"
            placeholder="Search name, look, dial…"
            aria-label="Search effects"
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
              className="absolute right-1 top-1/2 -translate-y-1/2 px-0.5 text-[11px] leading-none text-fg3 hover:text-fg1"
            >
              ×
            </button>
          )}
        </div>
        <Btn size="xs" tone="ghost" onClick={() => newGroupWith()} title="New group — right-click a card to file it, or drag it onto a group">
          + Group
        </Btn>
      </div>
      {searching && (
        <div className="grid grid-cols-2 gap-1.5 pb-1">
          {hits.map(card)}
          {hits.length === 0 && (
            <div className="col-span-2 rounded-md border border-dashed border-line px-2 py-2 text-[10px] text-fg4">
              No effect matches “{query.trim()}”
            </div>
          )}
        </div>
      )}
      {!searching && sections.map((s) => (
        <SectionDrop key={s.id} section={s}>
          <div
            className="group flex items-center gap-1.5 h-6 cursor-pointer select-none"
            onClick={() => renamingGroup !== s.id && toggleGroup(s.id)}
            onContextMenu={(e) => headerMenu(e, s)}
            onDoubleClick={() => !s.fixed && setRenamingGroup(s.id)}
            title={s.fixed ? undefined : 'Click to fold · double-click or right-click to rename'}
          >
            <span className="w-3 text-[9px] text-fg3">{s.collapsed ? '▶' : '▼'}</span>
            {renamingGroup === s.id ? (
              <RenameInput
                value={s.name}
                onDone={(v) => {
                  if (v) renameGroup(s.id, v);
                  setRenamingGroup(null);
                }}
                className="text-[11px] font-semibold"
              />
            ) : (
              <span className={'text-[11px] font-semibold truncate ' + (s.accent ? 'text-design' : 'text-fg2')}>{s.name}</span>
            )}
            <span className="text-[10px] text-fg4">{s.effects.length}</span>
            {s.collapsed && current && s.effects.includes(current) && (
              <span className="h-1.5 w-1.5 rounded-full bg-design" title={`${prettify(current)} is in here`} />
            )}
          </div>
          {!s.collapsed && (
            <div className="grid grid-cols-2 gap-1.5 pb-1">
              {s.effects.map(card)}
              {s.effects.length === 0 && (
                <div className="col-span-2 rounded-md border border-dashed border-line px-2 py-2 text-[10px] text-fg4">
                  Empty — drag an effect here, or right-click one → Move to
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

/** A picker section: an effect card dropped here is filed in it. */
function SectionDrop({ section, children }: { section: Section; children: React.ReactNode }) {
  const { dropProps, hovering } = usePathDrop(
    (paths) => moveEffect(paths[0].slice(EFFECT_DRAG.length), section.fixed ? null : section.id),
    (paths) => paths.filter((p) => p.startsWith(EFFECT_DRAG))
  );
  return (
    <div {...dropProps} className={'rounded-md ' + (hovering ? 'ring-1 ring-design bg-design/5' : '')}>
      {children}
    </div>
  );
}

function EffectCard({
  name,
  description,
  dials,
  needsClip,
  thumb,
  costBand,
  costMs,
  active,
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
  renaming: boolean;
  onPick: () => void;
  onMenu: (e: React.MouseEvent) => void;
  onRenamed: (v: string | null) => void;
}) {
  return (
    <div
      role="button"
      tabIndex={0}
      onPointerDown={(e) => {
        if (renaming) return;
        startPathDrag(e, () => ({ paths: [EFFECT_DRAG + name], thumb: null, url: thumb, label: prettify(name) }));
      }}
      onClick={() => !renaming && onPick()}
      onKeyDown={(e) => !renaming && (e.key === 'Enter' || e.key === ' ') && onPick()}
      onContextMenu={onMenu}
      title={(description ? description + '\n\n' : '') + (active ? 'Click to turn off · ' : '') + 'Right-click: rename, thumbnail, defaults, move, delete'}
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
          <RenameInput value={prettify(name)} onDone={onRenamed} className="text-[12px] font-medium" />
        ) : (
          <span className="flex items-center gap-1 min-w-0">
            <CostDot band={costBand} ms={costMs} />
            <span className="text-[12px] font-medium truncate">{prettify(name)}</span>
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

/** Autofocused one-shot name field: Enter/blur commits, Esc cancels (null). */
function RenameInput({ value, onDone, className = '' }: { value: string; onDone: (v: string | null) => void; className?: string }) {
  const [done, setDone] = useState(false);
  const finish = (v: string | null) => {
    if (done) return;
    setDone(true);
    onDone(v && v.trim() && v.trim() !== value ? v.trim() : null);
  };
  return (
    <input
      autoFocus
      defaultValue={value}
      spellCheck={false}
      onFocus={(e) => e.currentTarget.select()}
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === 'Enter') finish(e.currentTarget.value);
        if (e.key === 'Escape') finish(null);
      }}
      onBlur={(e) => finish(e.currentTarget.value)}
      className={'min-w-0 w-full bg-panel border border-line2 rounded px-1 outline-none ' + className}
    />
  );
}
