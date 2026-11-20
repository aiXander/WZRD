// The fixes for what a tile or a render carries over from another show's wall
// (`state/wallBound.ts`).
//
// - `TileIssuesModal`: behind a deck tile's ⚠. A map dial that holds a map this show
//   lacks gets one of this show's maps; a clip made for another wall is re-rendered
//   here ("More like this" on this show's surface and maps), kept, or removed.
// - `MissingInputsModal` (mounted once in App): a re-run found an input this show has
//   no counterpart for. A growth mask can be rendered here (free); anything else is
//   either used as it is, the other show's file, or the render is cancelled.

import { useEffect, useState } from 'react';
import { hubCall, libraryRecord, type RenderRecord } from '../api/hub';
import { MAP_CATALOG, mapLabel, useConditioningMaps } from '../state/conditioningMaps';
import { activeDeck, keepForeignClip, removeSlot, useDecks, type Slot } from '../state/decks';
import { displayName } from '../state/effectLibrary';
import { canMoreLike, moreLikeThis } from '../state/moreLike';
import { useStore } from '../state/store';
import { answerWallAsk, issueLine, rebaseArgs, setTileMap, useWallAsk, type Rebased, type TileIssue } from '../state/wallBound';
import { Modal } from '../ui/media/Modal';
import { Btn } from '../ui/primitives';

const fileName = (path: string) => path.split('/').pop() ?? path;

export function TileIssuesModal({ slot, row, issues, onClose }: { slot: NonNullable<Slot>; row: string; issues: TileIssue[]; onClose: () => void }) {
  const maps = useConditioningMaps();
  // Fixed issues leave the list; the last one closes the modal.
  useEffect(() => {
    if (!issues.length) onClose();
  }, [issues.length, onClose]);
  const name = slot.generator != null ? displayName(slot.generator) : fileName(slot.path);
  return (
    <Modal title={`${name}: made for another wall`} onClose={onClose} closeOnBackdrop width={460} height="auto">
      <div className="px-4 py-3 flex flex-col gap-3 text-[12px] leading-relaxed text-fg2">
        {issues.map((i) =>
          i.kind === 'map' ? (
            <MapFix key={i.dial} slot={slot} issue={i} have={maps.have ?? []} labels={maps.labels} />
          ) : (
            <ClipFix key={i.path} slot={slot} row={row} issue={i} onClose={onClose} />
          )
        )}
      </div>
    </Modal>
  );
}

function MapFix({ slot, issue, have, labels }: { slot: NonNullable<Slot>; issue: Extract<TileIssue, { kind: 'map' }>; have: string[]; labels: Record<string, string> }) {
  const usable = MAP_CATALOG.filter((m) => have.includes(m.id));
  // A growth dial is offered the growth maps first.
  const growth = issue.map.id.startsWith('growth');
  const first = usable.filter((m) => m.id.startsWith('growth') === growth);
  const rest = usable.filter((m) => m.id.startsWith('growth') !== growth);
  return (
    <div>
      <div>{issueLine(issue, labels)}.</div>
      {usable.length ? (
        <div className="mt-1.5 flex flex-wrap gap-1">
          {[...first, ...rest].map((m) => (
            <Btn key={m.id} size="xs" tone={m === issue.stands ? 'deck' : 'solid'} title={m.what} onClick={() => void setTileMap(slot.path, issue.dial, m.index)}>
              {mapLabel(m, labels)}
            </Btn>
          ))}
        </div>
      ) : (
        <div className="mt-1 text-fg3">This show has no conditioning maps yet: Show setup makes them when it builds the pack.</div>
      )}
    </div>
  );
}

function ClipFix({ slot, row, issue, onClose }: { slot: NonNullable<Slot>; row: string; issue: Extract<TileIssue, { kind: 'clip' }>; onClose: () => void }) {
  const [rec, setRec] = useState<RenderRecord | null>(null);
  const [busy, setBusy] = useState(false);
  const id = issue.ofEffect ? null : slot.id;
  useEffect(() => {
    let live = true;
    setRec(null);
    if (id) libraryRecord(id).then((r) => live && setRec(r), () => undefined);
    return () => {
      live = false;
    };
  }, [id]);
  const toast = useStore.getState().toast;
  const rerender = async () => {
    if (!rec) return;
    setBusy(true);
    try {
      const deck = activeDeck(useDecks.getState().doc)?.name;
      const jobs = await moreLikeThis(rec, 1, deck ? { deck, row } : undefined);
      if (jobs) {
        toast(`Rendering it for this wall: it arrives in ${deck ?? 'the deck'} marked NEW`, 'ok');
        onClose();
      }
    } catch (e) {
      toast(`Render refused: ${e}`, 'bad');
    } finally {
      setBusy(false);
    }
  };
  return (
    <div>
      <div>
        {issueLine(issue)}. <span className="text-fg3">({fileName(issue.path)})</span>
      </div>
      <div className="mt-1.5 flex flex-wrap gap-1">
        {rec && canMoreLike(rec) && (
          <Btn size="xs" tone="deck" disabled={busy} onClick={rerender} title={`Re-run its ${rec.tool} render on this show's surface and maps; the result lands in this row as a NEW tile`}>
            Render it for this wall
          </Btn>
        )}
        <Btn size="xs" onClick={() => void keepForeignClip(slot.path)} title="It plays as it is; the ⚠ goes away">
          Keep it as it is
        </Btn>
        <Btn size="xs" tone="danger" onClick={() => void removeSlot(slot.path)} title="Take the tile off this deck (the file stays)">
          Remove the tile
        </Btn>
      </div>
    </div>
  );
}

export function MissingInputsModal() {
  const ask = useWallAsk((s) => s.ask);
  const [busy, setBusy] = useState<string | null>(null);
  if (!ask) return null;
  const { rebase, project } = ask;
  const shows = [...new Set(rebase.missing.map((m) => m.from_show))].join(', ');
  const make = async (m: Rebased) => {
    setBusy(m.from);
    try {
      await hubCall('POST', '/api/tool', { tool: m.fix!.tool, args: m.fix!.args, project });
      // The hub finds what was just made; the rest of the list stays as it was.
      const next = await rebaseArgs(rebase.args, project);
      const cur = useWallAsk.getState().ask;
      if (cur !== ask) return;
      if (!next.missing.length) answerWallAsk(next.args);
      else useWallAsk.setState({ ask: { ...ask, rebase: next } });
    } catch (e) {
      useStore.getState().toast(`Could not make it for this wall: ${e}`, 'bad');
    } finally {
      setBusy(null);
    }
  };
  return (
    <Modal
      title="This show lacks an input of that render"
      onClose={() => answerWallAsk(null)}
      width={480}
      height="auto"
      footer={
        <>
          <div className="flex-1" />
          <Btn onClick={() => answerWallAsk(null)} title="Esc">
            Cancel
          </Btn>
          <Btn tone="amber" onClick={() => answerWallAsk(rebase.args)} title={`Render with the files of ${shows} where this show has none: they follow that wall's shapes`}>
            Render with {shows}’s
          </Btn>
        </>
      }
    >
      <div className="px-4 py-3 flex flex-col gap-2.5 text-[12px] leading-relaxed text-fg2">
        {rebase.missing.map((m) => (
          <div key={m.arg + m.from}>
            <div>
              <b className="text-fg">{m.what}</b> of “{m.from_show}” <span className="text-fg3">({m.arg}: {fileName(m.from)})</span>
            </div>
            {m.fix ? (
              <Btn size="xs" tone="deck" className="mt-1" disabled={busy != null} onClick={() => void make(m)} title="Grow the same fill over this show's wall (free), then use it">
                {busy === m.from ? 'Making it…' : 'Make it for this wall'}
              </Btn>
            ) : (
              <div className="text-fg3">{m.why ?? 'This show has none.'}</div>
            )}
          </div>
        ))}
      </div>
    </Modal>
  );
}
