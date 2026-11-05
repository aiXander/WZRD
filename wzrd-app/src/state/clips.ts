// What a deck slot does to the scene on DESIGN (gig C5, studio D1): play it on
// a target, stop it, or carry it to another target. The decks themselves (which
// slots sit in which row) live in `state/decks.ts`.
//
// A target is a region id or `group:<id>` (the group as one surface,
// `state/scene.ts`). Semantics, one rule: a row is a radio group — each target
// plays at most one slot on DESIGN. Play = it replaces whatever the target
// played; stop = the target plays nothing of it. Rows are independent: a group's
// clip and a member's own clip play at once and their light adds; neither stops
// the other.
//
// Clip or generator, callers say the same three things: `playSlot`, `stopSlot`,
// `refileSlot`. Each is one scene write (so one engine rebuild) made of `playOn`
// and `stopOn`, the only code that puts a slot on a layer or takes it off. In
// Design the wall follows at TAKE; in Live the write goes to the wall at once
// (and the draft), so "what plays" below means the room's leg.

import { commitDraftMutation, commitSceneMutation, editsTheWall } from './sceneCommit';
import { findLayerOrStage, inputsFor, layersAndStages, parseScene, rowOfSelect, selectForTarget, targetGroup, targetOfSelect, uniqueId, type Layer, type Scene, type Stage } from './scene';
import { useStore } from './store';

/** A deck clip's own settings (the slot's `settings`, `decks.json`). Absent
 *  keys are the engine's defaults: a render made for this surface, contained
 *  in its render frame on the stateless playhead. */
export type ClipSettings = {
  fit?: 'contain' | 'fill' | 'stretch' | 'original';
  placement?: 'region' | 'bounds' | 'canvas';
  /** Playhead rate; negative = reverse, 0 = held on its in point. */
  rate?: number;
  loop?: 'loop' | 'bounce';
  /** Trim, as fractions of the clip. */
  in?: number;
  out?: number;
  /** Start at the in point when triggered, instead of joining the free-running playhead. */
  restart?: boolean;
  zoom?: number;
  /** In units of the placement box. */
  pan?: [number, number];
  flip_h?: boolean;
  flip_v?: boolean;
  /** The layer's `gain`, set when the clip is triggered. Unset = the layer keeps its own. */
  gain?: number;
};

/** What it takes to play a slot: a clip's file, or a generator's effect + dials. */
export type Playable = {
  path: string;
  settings?: ClipSettings;
  generator?: string;
  params?: Record<string, unknown>;
};

/** A generator — a shader that makes its own picture — in a deck slot. Its slot
 *  path is `generator:<id>`, and while it plays its layer is `gen_<id>`: that
 *  link is what says which slot is playing, and it keeps the layer's knob
 *  overrides (keyed by layer id) with the slot between plays. */
const GENERATOR_PATH = 'generator:';
const GENERATOR_LAYER = 'gen_';
export const isGeneratorPath = (p: string) => p.startsWith(GENERATOR_PATH);
export const isGeneratorLayer = (id: string) => id.startsWith(GENERATOR_LAYER);
export const generatorPath = (id: string) => GENERATOR_PATH + id;
export const generatorLayerId = (path: string) => GENERATOR_LAYER + path.slice(GENERATOR_PATH.length);
const generatorPathOf = (layerId: string) => GENERATOR_PATH + layerId.slice(GENERATOR_LAYER.length);

/** The generator `target` plays in this scene, if any. */
export function generatorOn(layers: Layer[], target: string): { path: string; effect: string } | null {
  const b = layersAndStages(layers).find((x) => isGeneratorLayer(x.id) && rowOfSelect(x.select) === target);
  return b && typeof b.effect === 'string' ? { path: generatorPathOf(b.id), effect: b.effect } : null;
}

/** The effect behind a playing generator's slot path, in one leg's scene. */
export function generatorEffect(sceneJson: string, path: string): string | null {
  const id = generatorLayerId(path);
  const effect = findLayerOrStage(parseScene(sceneJson), id)?.effect;
  return typeof effect === 'string' ? effect : null;
}

/** Absolute form of a layer's `image.clip` (C5 paths may still be relative to
 *  the scene dir in older scenes). Slots are always absolute. */
function absClip(clip: string): string {
  if (clip.startsWith('/')) return clip;
  const dir = useStore.getState().project?.dir ?? '';
  return `${dir.replace(/\/+$/, '')}/${clip}`;
}

/** The slot path a layer plays, or null: compare this to a slot's `path`. */
function playedBy(b: Layer | Stage): string | null {
  if (isGeneratorLayer(b.id)) return generatorPathOf(b.id);
  const clip = b.params?.image?.clip;
  return typeof clip === 'string' ? absClip(clip) : null;
}

/** Row target → slot paths its layers play, in one leg's scene. A group layer
 *  counts however its members light: anything throwing light from a row has to
 *  show on that row and stop from its ■, or the wall has pixels no tile explains. */
export function clipsByTarget(sceneJson: string): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const b of layersAndStages(parseScene(sceneJson)?.layers ?? [])) {
    const target = rowOfSelect(b.select);
    const played = playedBy(b);
    if (target != null && played != null) (out[target] ??= []).push(played);
  }
  return out;
}

/** The scene the room's clip clicks act on: the wall in Live, else the draft. */
function roomSceneJson(): string {
  const st = useStore.getState();
  return editsTheWall() ? st.liveSceneJson || st.sceneJson : st.sceneJson;
}

/** Does `target` play `path` on the room's leg (anything at all, without a path)? */
function plays(target: string, path?: string): boolean {
  const played = clipsByTarget(roomSceneJson())[target] ?? [];
  return path == null ? played.length > 0 : played.includes(path);
}

/** The `image` param for a clip with these settings. */
function imageParam(clip: string, s: ClipSettings = {}): Record<string, unknown> {
  const { gain: _gain, ...rest } = s;
  return { clip, placement: 'region', rate: 1, ...rest };
}

// ---------- the scene edits ----------

/**
 * Take `path` (everything, without one) off `target`. A built-in `videoClip`
 * layer exists only to show its clip and a generator's layer only to run its
 * slot, so they go; any other effect with an `image` input is an author's work:
 * it just loses its `image` (C5: an absent image samples transparent) and keeps
 * every other setting.
 */
function stopOn(s: Scene, target: string, path?: string) {
  const hit = (b: Layer) => {
    const played = playedBy(b);
    return rowOfSelect(b.select) === target && played != null && (path == null || played === path);
  };
  s.layers = (s.layers ?? []).filter((b) => !(hit(b) && (b.effect === 'videoClip' || isGeneratorLayer(b.id))));
  dropStagesOn(s, target, path);
  for (const b of s.layers) {
    if (hit(b)) {
      const { image: _drop, ...rest } = b.params!;
      b.params = rest;
    }
  }
}

/** A stage that filters a clip rather than being the source: a clip effect stacked
 *  under another (`actions.ts::stackLayerEffect`). A clip played on its row goes into
 *  it, and stopping only takes its clip, so the chain survives a clip change. */
function isFilterStage(st: Stage): boolean {
  return !isGeneratorLayer(st.id) && st.effect !== 'videoClip' && takesClip(st as Layer);
}

/** Take a playing source off the stages of `target`'s layers; the effect stays.
 *  A filter stage keeps its place and loses only its clip. */
function dropStagesOn(s: Scene, target: string, path?: string) {
  for (const b of s.layers ?? []) {
    if (!b.stages || rowOfSelect(b.select) !== target) continue;
    b.stages = b.stages.filter((st) => {
      const played = playedBy(st);
      const hit = played != null && (path == null || played === path);
      if (hit && isFilterStage(st)) {
        const { image: _drop, ...rest } = st.params ?? {};
        st.params = rest;
        return true;
      }
      return !hit;
    });
    if (!b.stages.length) delete b.stages;
  }
}

/** An effect that processes a clip. A layer that reads the surface by itself isn't
 *  a clip slot: a clip gets its own layer. */
function takesClip(b: Layer): boolean {
  const { catalog } = useStore.getState();
  return inputsFor(b.effect, catalog).some((i) => i.type === 'image' && i.default == null);
}

/**
 * A stacked chain on the row (`actions.ts::stackLayerEffect`): the clip feeds its first
 * stage, so every effect on top keeps running. A generator stacked under (picked on the
 * layer, not a deck slot) is the row's source, so the clip takes its place as a plain
 * clip stage. Returns the chain's layer id, or null when the row has none.
 */
function feedChain(layers: Layer[], target: string, path: string, settings?: ClipSettings): string | null {
  const chained = layers.filter((b) => rowOfSelect(b.select) === target && b.stages?.length);
  const chain = chained.find((b) => targetOfSelect(b.select) === target) ?? chained[0];
  if (!chain) return null;
  const first = chain.stages![0];
  if (isFilterStage(first)) first.params = { ...(first.params ?? {}), image: imageParam(path, settings) };
  else chain.stages![0] = { id: first.id, effect: 'videoClip', params: { image: imageParam(path, settings) } };
  return chain.id;
}

/** Put a slot on `target`, replacing what the row played. Returns its layer id. */
function playOn(s: Scene, slot: Playable, target: string): string {
  return slot.generator ? playGeneratorOn(s, slot, slot.generator, target) : playClipOn(s, slot, target);
}

/**
 * Set `image.clip` on the target's first layer whose effect declares an `image`
 * input, else add `clip_<target>` playing it through the built-in `videoClip`.
 *
 * How it plays is the clip's: its settings, else the defaults — never what the
 * previous clip on this row was set to. An author's own effect is the one
 * exception: a slot with no settings keeps that layer's placement and rate.
 */
function playClipOn(s: Scene, { path, settings }: Playable, target: string): string {
  const { catalog } = useStore.getState();
  // The row is a radio group: a clip replaces a generator too.
  const layers = (s.layers ?? []).filter((b) => !(isGeneratorLayer(b.id) && rowOfSelect(b.select) === target));
  s.layers = layers;
  dropStagesOn(s, target);
  const chain = feedChain(layers, target, path, settings);
  if (chain) return chain;
  // What the row already plays is what this replaces, even on a layer lighting a
  // group's members one by one, which keeps lighting them that way.
  const onRow = layers.filter((b) => rowOfSelect(b.select) === target && takesClip(b));
  const exact = (b: Layer) => targetOfSelect(b.select) === target;
  let layer = onRow.find((b) => exact(b) && b.params?.image?.clip) ?? onRow.find((b) => b.params?.image?.clip) ?? onRow.find(exact);
  // A clipless clip effect lighting a group's members one by one is dark. It takes
  // this clip as one surface, rather than a second layer appearing beside it.
  if (!layer && targetGroup(target) != null && onRow[0]) {
    layer = onRow[0];
    layer.select = selectForTarget(target);
  }
  if (layer) {
    const prev = layer.params?.image && typeof layer.params.image === 'object' ? layer.params.image : {};
    const image =
      settings || layer.effect === 'videoClip'
        ? imageParam(path, settings)
        : { ...imageParam(path), placement: prev.placement ?? 'region', rate: prev.rate ?? 1 };
    layer.params = {
      ...(layer.params ?? {}),
      image,
      ...(settings?.gain != null ? { gain: settings.gain } : {}),
    };
    return layer.id;
  }
  const id = uniqueId(`clip_${target}`, new Set(layers.map((b) => b.id)));
  const gain = catalog.videoClip?.inputs.find((i) => i.name === 'gain')?.default;
  layers.push({
    id,
    select: selectForTarget(target),
    effect: 'videoClip',
    params: {
      image: imageParam(path, settings),
      ...(settings?.gain != null ? { gain: settings.gain } : gain != null ? { gain: Number(gain) } : {}),
    },
  });
  return id;
}

/** Play a generator on a row. A clip effect there reads it (the generator becomes
 *  that layer's stage, so the effect keeps working); with none it is a layer of its
 *  own. Already running on another row, it moves, current dials and all (the slot's
 *  copy trails them); else it starts from the dials the slot remembers. */
function playGeneratorOn(s: Scene, slot: Playable, effect: string, target: string): string {
  const id = generatorLayerId(slot.path);
  const running = findLayerOrStage(s, id);
  stopOn(s, target);
  const layers = (s.layers ?? []).filter((b) => b.id !== id);
  for (const b of layers) {
    if (!b.stages?.some((st) => st.id === id)) continue;
    b.stages = b.stages.filter((st) => st.id !== id);
    if (!b.stages.length) delete b.stages;
  }
  s.layers = layers;
  const source = {
    id,
    effect: running?.effect ?? effect,
    params: running?.params ?? structuredClone(slot.params ?? {}),
  };
  const readers = layers.filter((b) => rowOfSelect(b.select) === target && b.effect !== 'videoClip' && !isGeneratorLayer(b.id) && takesClip(b));
  const reader = readers.find((b) => targetOfSelect(b.select) === target) ?? readers[0];
  // A stacked chain keeps its filters: the generator goes underneath them. Not under a
  // filter that keeps a memory: a memory stage fed by another stage crashes the engine
  // (see `actions.ts::stackLayerEffect`), so the generator plays as a layer of its own.
  const filters = (reader?.stages ?? []).filter(isFilterStage);
  const { catalog } = useStore.getState();
  if (reader && !filters.some((st) => catalog[st.effect]?.memory)) {
    reader.stages = [source, ...filters];
    return reader.id;
  }
  layers.push({ ...source, select: selectForTarget(target) });
  return id;
}

/** One scene write, through sceneCommit like every other. The layer `edit`
 *  returns becomes the selection (the row playing is the row you're on); with
 *  none, a selection whose layer just went is dropped. */
function commitEdit(edit: (s: Scene) => string | void, draftOnly = false) {
  let playing = '';
  (draftOnly ? commitDraftMutation : commitSceneMutation)((s: Scene) => {
    playing = edit(s) ?? '';
    return s;
  });
  const st = useStore.getState();
  if (playing) {
    st.setSelectedRegionId(null);
    st.setSelectedGroupId(null);
    st.setSelectedLayerId(playing);
  } else if (st.selectedLayerId && !parseScene(roomSceneJson())?.layers?.some((b) => b.id === st.selectedLayerId)) {
    st.setSelectedLayerId(null);
  }
}

// ---------- what the deck calls ----------

/** Play a slot on `target` on the room's leg. */
export function playSlot(slot: Playable, target: string) {
  commitEdit((s) => playOn(s, slot, target));
}

/** Stop `path` on `target` on the room's leg — or whatever it plays, without a path
 *  (the row's ■). `draftOnly`: never the wall, even in Live (deck housekeeping). */
export function stopSlot(target: string, path?: string, draftOnly = false) {
  const onDraft = (clipsByTarget(useStore.getState().sceneJson)[target] ?? []).some((p) => path == null || p === path);
  if (draftOnly ? onDraft : plays(target, path)) commitEdit((s) => stopOn(s, target, path), draftOnly);
}

/** A slot was re-filed from row `from` to row `to` (null: a row that can't play).
 *  If it plays on `from` it now plays on `to` instead. If it doesn't, nothing
 *  changes: filing a clip away never starts it. */
export function refileSlot(slot: Playable, from: string, to: string | null) {
  if (!plays(from, slot.path)) return;
  commitEdit((s) => {
    const id = to != null ? playOn(s, slot, to) : undefined;
    // After playOn: a generator's running layer has moved by now, with its dials.
    stopOn(s, from, slot.path);
    return id;
  });
}

/** A clip's settings changed: if it plays on `target` on the room's leg, it
 *  follows at once (through sceneCommit, so a slider drag coalesces). The stream
 *  carries over: position holds, nothing restarts. */
export function applyClipSettings(clip: string, target: string, settings: ClipSettings) {
  if (!plays(target, clip)) return;
  commitSceneMutation((s: Scene) => {
    for (const b of s.layers ?? []) {
      if (rowOfSelect(b.select) !== target || playedBy(b) !== clip) continue;
      b.params = {
        ...b.params,
        image: imageParam(clip, settings),
        ...(settings.gain != null ? { gain: settings.gain } : {}),
      };
    }
    return s;
  });
}

/** A file replaced another in its slot (smoothed, or back to the original): what
 *  plays it on the room's leg follows, keeping its settings. */
export function swapClipInScene(from: string, to: string) {
  const hit = (b: Layer) => playedBy(b) === from;
  if (!parseScene(roomSceneJson())?.layers?.some(hit)) return;
  commitSceneMutation((s: Scene) => {
    for (const b of s.layers ?? []) {
      if (hit(b)) b.params = { ...b.params, image: { ...b.params!.image, clip: to } };
    }
    return s;
  });
}
