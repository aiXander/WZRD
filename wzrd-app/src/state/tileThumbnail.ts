// "Update thumbnail" on a deck tile (its right-click, or P on the cursor's tile):
// the tile's picture becomes what its layer shows right now, alone: no other
// layers, no surface photo, no masters. A clip's lands on its library thumbnail
// (`clip_thumbnail`: the engine's `layer.snapshot` of the leg the stage shows,
// else the other one that plays it, written by the shell); a
// generator's is its effect's `preview.jpg` (`effectLibrary.ts::updateThumbnail`).

import { clipThumbnail } from '../api/ipc';
import { legSceneJson } from './actions';
import { clipsByLayer } from './clips';
import { rowLayer, useDecks, type Slot } from './decks';
import { updateThumbnail } from './effectLibrary';
import { legOf, useStore } from './store';

export const THUMB_LABEL = 'Update thumbnail';
export const THUMB_TITLE = 'The tile’s picture becomes this frame of its layer, alone (no other layers, no surface) · P';

export async function retakeTileThumbnail(slot: NonNullable<Slot>, row: string): Promise<void> {
  const { toast } = useStore.getState();
  if (slot.generator) {
    if (await updateThumbnail(slot.generator)) toast('Thumbnail updated', 'ok', { ms: 1500 });
    return;
  }
  // The stage's leg first: it is the one rendering (an idle draft decodes no clip frames).
  const layer = rowLayer(row);
  const stage = legOf(useStore.getState());
  const leg = ([stage, stage === 'live' ? 'design' : 'live'] as const).find(
    (l) => layer && (clipsByLayer(legSceneJson(l))[layer] ?? []).includes(slot.path)
  );
  if (!layer || !leg) {
    toast('Cue or fire this clip first: the thumbnail is the frame its layer shows now', 'warn');
    return;
  }
  try {
    const { thumb } = await clipThumbnail(layer, leg, slot.path);
    // Same file, new picture: the rev busts the webview's image cache, `indexed`
    // refetches the slot info (a clip that had no thumbnail now has one).
    useDecks.setState((s) => ({ indexed: s.indexed + 1, thumbRev: { ...s.thumbRev, [thumb]: (s.thumbRev[thumb] ?? 0) + 1 } }));
    toast('Thumbnail updated', 'ok', { ms: 1500 });
  } catch (e) {
    toast(`Thumbnail failed: ${e}`, 'bad');
  }
}
