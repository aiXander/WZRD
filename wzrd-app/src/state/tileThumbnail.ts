// A deck tile's picture.
//
// - **Its own** (`slot.thumb`, a JPEG in `<show>/.wzrd/thumbs/`): "Update thumbnail"
//   (a tile's right-click, the clip settings panel, P on the cursor's tile) takes it
//   from the layer that plays the tile right now, alone and with that layer's FX stack
//   off: the clip (with its own fit, turn, zoom…) or the generator (with its dials),
//   never a layer effect, a master, another layer or the surface photo. Every retake is
//   a new file, so copies of a tile (a duplicate, a paste, the same clip in another
//   deck) start with the same picture and part ways when one is retaken. The shell
//   deletes pictures no slot names once they are a day old (`decks.rs::thumbs_in`).
// - **Else the shared one**: a clip's library thumbnail, a generator's or effect
//   tile's shader `preview.jpg`. A tile retake never touches those.
// - A clip tile with no picture at all gets a library thumbnail by itself
//   (`fillMissingThumbnails`): the hub indexes the file, which takes a frame from
//   its middle.

import { useEffect, useMemo } from 'react';
import { indexPaths } from '../api/hub';
import { tileThumbnail } from '../api/ipc';
import { call } from '../api/transport';
import { legSceneJson } from './actions';
import { clipsOfLayers, generatorLayerId } from './clips';
import { activeDeck, rowLayer, setSlotThumb, useDecks, type Slot } from './decks';
import { readChain } from './fxChain';
import { hubUp } from './hub';
import { parseScene } from './scene';
import { legOf, useStore } from './store';

export const THUMB_LABEL = 'Update thumbnail';
export const THUMB_TITLE = 'The tile’s picture becomes this frame of its clip or generator, alone (no layer effects, no masters, no surface) · P';

export const RESET_THUMB_LABEL = 'Reset thumbnail';
export const RESET_THUMB_TITLE = 'Drop this tile’s own picture: back to the clip’s or the shader’s shared one';

type Leg = 'design' | 'live';

/** The layer of `row` on `leg` when it plays `slot` there, else null. */
function playingLayer(slot: NonNullable<Slot>, row: string, leg: Leg) {
  const id = rowLayer(row);
  const layer = (parseScene(legSceneJson(leg))?.layers ?? []).find((l) => l.id === id);
  if (!layer) return null;
  // A generator or effect tile plays as the stage (or layer) carrying its id.
  const plays = slot.generator
    ? [...(layer.stages ?? []), layer].some((e) => e.id === generatorLayerId(slot.path))
    : (clipsOfLayers([layer])[layer.id] ?? []).includes(slot.path);
  return plays ? layer : null;
}

/** U: retake the picture of the tile `row` plays on the wall, else in the draft
 *  (no need to put the cursor on it first, as P does). */
export function retakePlayingThumbnail(row: string | null): void {
  const slots = (row && activeDeck(useDecks.getState().doc)?.rows[row]) || [];
  for (const leg of ['live', 'design'] as const) {
    const slot = slots.find((s) => s && playingLayer(s, row!, leg));
    if (slot) return void retakeTileThumbnail(slot, row!);
  }
  useStore.getState().toast('This row plays no tile: fire one first, or aim the row it plays on', 'warn');
}

export async function retakeTileThumbnail(slot: NonNullable<Slot>, row: string): Promise<void> {
  const st = useStore.getState();
  const id = rowLayer(row);
  // The stage's leg first: it is the one rendering (an idle draft decodes no clip frames).
  const stage = legOf(st);
  let found: { leg: Leg; bypass: string[] } | null = null;
  for (const leg of [stage, stage === 'live' ? 'design' : 'live'] as const) {
    const layer = playingLayer(slot, row, leg);
    if (!layer) continue;
    // The layer's effects sit out; the tile's own clip or generator is the chain's source.
    found = { leg, bypass: readChain(layer, st.catalog).fx.map((e) => e.id) };
    break;
  }
  if (!id || !found) {
    st.toast('Cue or fire this tile first: its thumbnail is the frame it shows now', 'warn');
    return;
  }
  try {
    const { name, url } = await tileThumbnail(id, found.leg, found.bypass);
    useDecks.setState((s) => ({ tileThumbs: { ...s.tileThumbs, [name]: url } }));
    await setSlotThumb(slot.path, name);
    st.toast('Thumbnail updated', 'ok', { ms: 1500 });
  } catch (e) {
    st.toast(`Thumbnail failed: ${e}`, 'bad');
  }
}

/** Names the shell had no file for: they fall back to the shared picture, unasked again. */
const gone = new Set<string>();
let loadedFor: string | null = null;

/** Keeps `useDecks.tileThumbs` holding every picture the show's decks name: read once
 *  per show, and again when a name appears that isn't held (another seat's retake). */
export function useTileThumbs() {
  const project = useDecks((s) => s.project);
  const doc = useDecks((s) => s.doc);
  const held = useDecks((s) => s.tileThumbs);
  const key = useMemo(() => {
    const names = new Set<string>();
    doc?.decks.forEach((d) => Object.values(d.rows).forEach((ss) => ss.forEach((s) => s?.thumb && names.add(s.thumb))));
    return [...names].sort().join('\n');
  }, [doc]);
  useEffect(() => {
    if (!project || !doc) return;
    const keep = key ? key.split('\n') : [];
    if (loadedFor === project && keep.every((n) => n in held || gone.has(n))) return;
    loadedFor = project;
    call<Record<string, string>>('tile_thumbs', { keep })
      .then((got) => {
        keep.forEach((n) => n in got || gone.add(n));
        // Merged: a retake may have landed while this read was out.
        useDecks.setState((s) => ({ tileThumbs: { ...s.tileThumbs, ...got } }));
      })
      .catch((e) => console.warn('tile_thumbs', e));
  }, [project, doc, key, held]);
}

const tried = new Set<string>();
/** Clip tiles whose file is on disk but has no picture (a clip copied into the show,
 *  which no folder listing ever indexed): the hub indexes them, then the grid
 *  refetches. Each file is tried once per session, so one ffmpeg can't read isn't
 *  retried on every deck change; with the hub down it waits for the next change. */
export async function fillMissingThumbnails(items: { path: string; exists?: boolean; thumb?: string | null }[]): Promise<void> {
  const bare = items.filter((i) => i.exists && !i.thumb && !tried.has(i.path)).map((i) => i.path);
  if (!bare.length || !hubUp()) return;
  bare.forEach((p) => tried.add(p));
  try {
    if (await indexPaths(bare)) useDecks.setState((s) => ({ indexed: s.indexed + 1 }));
  } catch (e) {
    bare.forEach((p) => tried.delete(p));
    console.warn('tile thumbnails:', e);
  }
}
