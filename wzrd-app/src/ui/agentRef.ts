// "Copy for agent": a few plain lines that let a coding/MCP agent find a piece
// on disk and in the show, pasted after a request ("make a version of this
// shader but…"). Every right-click menu on a tile, layer row, FX entry or effect
// card offers it. Lines say what each value is, so the agent needs no context.

import { readEffect } from '../api/ipc';
import type { Slot } from '../state/decks';
import { rowLayer } from '../state/deckRows';
import { displayName } from '../state/effectLibrary';
import { useStore } from '../state/store';
import { copyTextLater } from './media/copyPath';

const q = (s: string) => JSON.stringify(s);

function showLines(): string[] {
  const p = useStore.getState().project;
  return p ? [`show: ${q(p.name)} (scene ${p.scene_path}; decks ${p.scene_path.replace(/[^/]*$/, "")}decks.json)`] : [];
}

/** The effect's id, card name and shader file (built-ins have no file). */
async function effectLines(effect: string): Promise<string[]> {
  const kind = useStore.getState().catalog[effect]?.kind;
  const lines = [`effect id: ${effect} (card name ${q(displayName(effect))}; view_media "effect:${effect}", upsert_effect)`];
  if (kind === 'builtin') return [...lines, 'shader: built into render-core (no file in the effects library)'];
  try {
    const { path } = await readEffect(effect);
    if (path) lines.push(`shader: ${path}`);
  } catch {
    lines.push('shader: not found in the effects library');
  }
  return lines;
}

/** Dials as JSON, numbers to 3 decimals (fader noise is no use to an agent). */
const json = (v: unknown) => JSON.stringify(v, (_k, x) => (typeof x === 'number' ? Math.round(x * 1000) / 1000 : x));

async function slotText(slot: NonNullable<Slot>, row: string, deck: string | null): Promise<string> {
  const layer = rowLayer(row);
  const where = [
    deck && `deck ${q(deck)}`,
    layer ? `row of layer ${q(layer)} (view_media "layer:${layer}")` : 'unassigned row',
  ].filter(Boolean);
  if (slot.generator) {
    const clip = (slot.params?.image as { clip?: unknown } | undefined)?.clip;
    const { image: _image, ...dials } = slot.params ?? {};
    return [
      `WZRD ${typeof clip === 'string' ? 'effect-over-clip' : 'generator'} tile ${q(displayName(slot.generator))}`,
      ...(await effectLines(slot.generator)),
      ...(typeof clip === 'string' ? [`runs over clip: ${clip}`] : []),
      ...(Object.keys(dials).length ? [`this tile's dials: ${json(dials)}`] : []),
      `on: ${where.join(', ')}; slot ${q(slot.path)} in decks.json`,
      ...showLines(),
    ].join('\n');
  }
  const name = slot.path.split('/').pop() ?? slot.path;
  return [
    `WZRD clip ${q(name)}`,
    `file: ${slot.path}`,
    ...(slot.id ? [`render id: ${slot.id}`] : []),
    ...(slot.source ? [`made from: ${slot.source}`] : []),
    ...(slot.settings && Object.keys(slot.settings).length ? [`this tile's clip settings: ${json(slot.settings)}`] : []),
    `on: ${where.join(', ')} (decks.json)`,
    ...showLines(),
  ].join('\n');
}

async function layerText(layerId: string, name: string, effect: string | null): Promise<string> {
  return [
    `WZRD layer ${q(name)} (layer id: ${layerId}; view_media "layer:${layerId}", upsert_layer)`,
    ...(effect ? await effectLines(effect) : []),
    ...showLines(),
  ].join('\n');
}

async function fxText(layerId: string, entryId: string, effect: string, source: boolean): Promise<string> {
  const stage = entryId === layerId ? '' : ` (stage id: ${entryId})`;
  return [
    `WZRD ${source ? 'source generator' : 'FX'} ${q(displayName(effect))} in the FX stack of layer ${q(layerId)}${stage}`,
    ...(await effectLines(effect)),
    ...showLines(),
  ].join('\n');
}

async function effectText(effect: string): Promise<string> {
  return [`WZRD effect ${q(displayName(effect))}`, ...(await effectLines(effect))].join('\n');
}

/** Runs inside the menu click: the clipboard write must start before any await. */
async function copy(text: Promise<string>, what: string) {
  const toast = useStore.getState().toast;
  try {
    await copyTextLater(text);
    toast(`Copied ${what} for an agent`, 'ok');
  } catch (e) {
    toast(`Copy failed: ${e}`, 'bad');
  }
}

export const AGENT_REF_LABEL = 'Copy for agent';
export const AGENT_REF_TITLE = 'Copies its id, file paths and place in the show: paste it to an agent with what you want';

export const copySlotRef = (slot: NonNullable<Slot>, row: string, deck: string | null) =>
  copy(slotText(slot, row, deck), slot.generator ? displayName(slot.generator) : 'the clip');
export const copyLayerRef = (layerId: string, name: string, effect: string | null) => copy(layerText(layerId, name, effect), name);
export const copyFxRef = (layerId: string, entryId: string, effect: string, source = false) =>
  copy(fxText(layerId, entryId, effect, source), displayName(effect));
export const copyEffectRef = (effect: string) => copy(effectText(effect), displayName(effect));
