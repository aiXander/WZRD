// What a deck slot does to the scene (gig C5, studio D1, show-room D4): play it on a
// row, stop it, or carry it to another row. The decks themselves (which slots sit in
// which row) live in `state/decks.ts`, the row rules in `state/deckRows.ts`.
//
// **A row is a layer** (Resolume's grid). Its slots play into that layer's chain: the
// layer's source (its first stage, or its own `image`), so changing clips keeps every
// effect on it. One rule: a row is a radio group, its layer plays at most one slot per
// leg. Play = it replaces whatever the layer played; stop = the layer plays nothing and
// stays, dark (its effects, faders and pins with it). Rows are independent: two layers
// on one region are two rows, each playing its own clip, and their light adds.
//
// A row whose layer isn't on the leg a click acts on (removed: a dormant row; or only on
// the other leg) gets it back: the other leg's copy with its effects, else a plain clip
// layer on the row's saved target (`RowRef.select`), under the row's own id.
//
// Callers say three things: `playSlot`, `stopSlot`, `refileSlot`. Each is one scene write
// (one engine rebuild) made of `playInto` and `stopOn`, the only code that puts a slot on
// a layer or takes it off. A cue writes the draft (the wall follows at TAKE); a fire goes
// to the wall at once (and the draft), so "what plays" below means the aimed leg
// (`actions.ts::fireSlot`).

import type { LegName } from '../api/ipc';
import { commitDraftMutation, commitOnLeg, commitSceneMutation, editsTheWall } from './sceneCommit';
import { PLAIN_CLIP, findLayerOrStage, inputsFor, layersAndStages, needsClip, parseScene, rowOfSelect, sceneJsonFor, uniqueId, type Layer, type Scene, type Stage } from './scene';
import { showName } from './hub';
import { peekProjectInfo, refreshProjectInfo } from './projectAssets';
import { useStore } from './store';

/** How a show fills a frame with a clip that wasn't made for it (`project.json`
 *  `clip_fill`, set in show setup). A rotation only turns a clip whose orientation
 *  is the opposite of its frame's. */
export type ClipFill = 'mirror' | 'fill' | 'contain' | 'stretch' | 'rotate_cw' | 'rotate_ccw';
export const CLIP_FILLS: { id: ClipFill; label: string; title: string }[] = [
  { id: 'mirror', label: 'Mirror', title: 'A clip much narrower (or flatter) than its frame shows twice, mirrored about the centre, scaled until it fills. Any other clip fills.' },
  { id: 'fill', label: 'Fill', title: 'Scaled until it covers the frame; what overflows is cut' },
  { id: 'contain', label: 'Fit', title: 'All of the clip, uniformly; the rest of the frame stays dark' },
  { id: 'stretch', label: 'Stretch', title: 'Exactly the frame, distorting the aspect' },
  { id: 'rotate_cw', label: 'Rotate 90°', title: 'A portrait clip on a landscape frame (or the reverse) turns 90° clockwise, then fills' },
  { id: 'rotate_ccw', label: 'Rotate −90°', title: 'The same, turned counter-clockwise' },
];

/** The open show's clip fill; WZRD's own (mirror) until the hub has answered. */
function showClipFill(): ClipFill {
  const show = showName();
  const info = show ? peekProjectInfo(show) : null;
  if (show && !info) void refreshProjectInfo(show);
  return info?.clip_fill ?? 'mirror';
}

/** A deck clip's own settings (the slot's `settings`, `decks.json`). Absent
 *  keys are the engine's defaults: a render made for this surface, contained
 *  in its render frame on the stateless playhead. */
export type ClipSettings = {
  /** `auto` = the show's clip fill (`showClipFill`), resolved when the clip is put on a layer. */
  fit?: 'auto' | 'contain' | 'fill' | 'mirror' | 'stretch' | 'original';
  /** Degrees clockwise. Unset under `auto`, the show's clip fill may turn it. */
  rotate?: 0 | 90 | -90;
  placement?: 'region' | 'bounds' | 'canvas';
  /** Playhead rate; negative = reverse, 0 = held on its in point. */
  rate?: number;
  /** Beat sync: one pass of the trimmed clip lasts this many beats at whatever tempo is tapped,
   *  on the beat; `rate` then only gives the direction. Unset = plays at `rate`. */
  beats?: number;
  /** `seamless`: the end cross-fades into the start over `seam`, live in the engine (the loop gets that much shorter). */
  loop?: 'loop' | 'bounce' | 'seamless';
  /** A seamless loop's cross-fade, seconds of clip (unset = the engine's 2 s; capped at half the trimmed clip). */
  seam?: number;
  /** Trim, as fractions of the clip. */
  in?: number;
  out?: number;
  /** Start at the in point when triggered (unset = true, `imageParam`); false joins the free-running playhead. */
  restart?: boolean;
  zoom?: number;
  /** In units of the placement box. */
  pan?: [number, number];
  flip_h?: boolean;
  flip_v?: boolean;
  /** Under a mirror fill: how much the two copies overlap and cross-fade, as a fraction of the clip's width (0–0.4). */
  mirror_blend?: number;
  /** Retired (the clip menu's Level): still in old decks, no longer applied. */
  gain?: number;
};

/** What it takes to play a slot: a clip's file, or a generator's effect + dials. */
export type Playable = {
  path: string;
  settings?: ClipSettings;
  generator?: string;
  params?: Record<string, unknown>;
};

/** A deck row: its layer's id, and what that layer lights (for when it has to come back). */
export type RowRef = { layer: string; select: any };

/** A generator — a shader that makes its own picture — in a deck slot. Its slot
 *  path is `generator:<id>`, and while it plays its stage is `gen_<id>`: that
 *  link is what says which slot is playing, and it keeps the stage's knob
 *  overrides (keyed by id) with the slot between plays. */
const GENERATOR_PATH = 'generator:';
const GENERATOR_LAYER = 'gen_';
export const isGeneratorPath = (p: string) => p.startsWith(GENERATOR_PATH);
export const isGeneratorLayer = (id: string) => id.startsWith(GENERATOR_LAYER);
export const generatorPath = (id: string) => GENERATOR_PATH + id;
export const generatorLayerId = (path: string) => GENERATOR_LAYER + path.slice(GENERATOR_PATH.length);
const generatorPathOf = (layerId: string) => GENERATOR_PATH + layerId.slice(GENERATOR_LAYER.length);

/** A layer or stage running a deck generator slot: a `gen_<id>` with an effect. An FX
 *  slot's (an effect over a clip) carries that clip in its own `image`, so the clip
 *  doesn't make it a clip player: it still plays slot `generator:<id>`. */
export const runsGenerator = (b: Layer | Stage) => isGeneratorLayer(b.id) && b.effect !== PLAIN_CLIP;

/** The effect behind a playing generator's slot path, among one leg's layers (a
 *  scene's, or `scene.ts::layerStructure`'s: it keeps what this reads). */
export function generatorEffect(layers: Layer[], path: string): string | null {
  const b = findLayerOrStage({ layers }, generatorLayerId(path));
  return b && runsGenerator(b) && typeof b.effect === 'string' ? b.effect : null;
}

/** Absolute form of a layer's `image.clip` (C5 paths may still be relative to
 *  the scene dir in older scenes). Slots are always absolute. */
function absClip(clip: string): string {
  if (clip.startsWith('/')) return clip;
  const dir = useStore.getState().project?.dir ?? '';
  return `${dir.replace(/\/+$/, '')}/${clip}`;
}

/** The slot path a layer or stage plays, or null: compare this to a slot's `path`. */
function playedBy(b: Layer | Stage): string | null {
  if (runsGenerator(b)) return generatorPathOf(b.id);
  const clip = b.params?.image?.clip;
  return typeof clip === 'string' ? absClip(clip) : null;
}

/** Layer id → slot paths it (or its chain) plays, in one leg's scene. */
export const clipsByLayer = (sceneJson: string) => clipsOfLayers(parseScene(sceneJson)?.layers ?? []);

/** The same over one leg's layers: a scene's, or `scene.ts::layerStructure`'s (it
 *  keeps the bound clips and the ids + effects this reads), so a view needn't parse. */
export function clipsOfLayers(layers: Layer[]): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const b of layers) {
    const played = [...(b.stages ?? []), b].map(playedBy).filter((p): p is string => p != null);
    if (played.length) out[b.id] = played;
  }
  return out;
}

/** Every slot path one leg's scene plays. */
export const playedPaths = (sceneJson: string) => new Set(Object.values(clipsByLayer(sceneJson)).flat());

/** The scene a clip click acts on: the wall when aimed there, else the draft. */
function roomSceneJson(): string {
  const st = useStore.getState();
  return sceneJsonFor(st, editsTheWall() ? 'live' : 'design');
}

/** Does `layer` play `path` on the aimed leg (anything at all, without a path)? */
function plays(layer: string, path?: string, json = roomSceneJson()): boolean {
  const played = clipsByLayer(json)[layer] ?? [];
  return path == null ? played.length > 0 : played.includes(path);
}

/** The `image` param for a clip with these settings. A deck trigger starts the clip
 *  at its in point unless the slot says Free-run (`restart: false`): the engine's
 *  own default is the free-running clock, on which a newly fired clip would show
 *  whatever frame the clock is at (looking like it took over the previous clip's
 *  time). On a clip already playing, `restart` changes nothing: its stream carries over. */
export function imageParam(clip: string, s: ClipSettings = {}): Record<string, unknown> {
  const { gain: _retired, ...rest } = s;
  const image: Record<string, unknown> = { clip, placement: 'region', rate: 1, restart: true, ...rest };
  if (s.fit === 'auto') {
    const fill = showClipFill();
    const turn = fill === 'rotate_cw' ? 90 : fill === 'rotate_ccw' ? -90 : null;
    image.fit = turn ? 'fill' : fill;
    if (turn && s.rotate == null) Object.assign(image, { rotate: turn, rotate_auto: true });
  }
  return image;
}

const withoutImage = (params: Record<string, any> = {}) => {
  const { image: _drop, ...rest } = params;
  return rest;
};

// ---------- a layer's chain: source + filters ----------

/** An effect that processes a clip. One that reads the surface by itself isn't. */
function takesClip(b: Layer | Stage): boolean {
  const { catalog } = useStore.getState();
  return needsClip({ inputs: inputsFor(b.effect, catalog) });
}

/** A stage that filters a clip rather than being the source (the FX stack, `state/fxChain.ts`). */
const isFilterStage = (st: Stage) => !isGeneratorLayer(st.id) && st.effect !== PLAIN_CLIP && takesClip(st);

/** The stage the layer's chain starts from (a generator or a plain clip), or null. */
const sourceStage = (b: Layer): Stage | null => (b.stages?.[0] && !isFilterStage(b.stages[0]) ? b.stages[0] : null);

/** Take the source off the layer's chain: its source stage goes, the effect reading
 *  the clip loses it. The layer and its filters stay. */
function clearSource(b: Layer) {
  if (sourceStage(b)) b.stages = b.stages!.slice(1);
  if (b.stages?.length) b.stages[0].params = withoutImage(b.stages[0].params);
  else {
    delete b.stages;
    b.params = withoutImage(b.params);
  }
}

/** A layer that is a deck generator itself (`gen_<id>` lighting a target, how a
 *  generator played before rows were layers): playing into it, it becomes a plain
 *  layer under `fresh`, so its id no longer claims a slot. */
function unwrapGeneratorLayer(b: Layer, fresh: string) {
  if (!runsGenerator(b)) return;
  b.id = fresh;
  b.effect = PLAIN_CLIP;
  b.params = gainDefault();
  delete b.stages;
}

function gainDefault(): Record<string, any> {
  const gain = useStore.getState().catalog[PLAIN_CLIP]?.inputs.find((i) => i.name === 'gain')?.default;
  return gain != null ? { gain: Number(gain) } : {};
}

/** The layer of row `row` in this scene; brought back (the other leg's copy, else a
 *  plain clip layer on its target) when it isn't there. Brought back under `fresh`
 *  when a stage here already holds the row's id (a generator wrapped under a new
 *  layer): ids share one space, so the engine would reject it; the row follows. */
function rowLayerIn(s: Scene, row: RowRef, template: Layer | null, fresh: string): Layer {
  const layers = (s.layers ??= []);
  const b = layers.find((x) => x.id === row.layer);
  if (b) return b;
  const back: Layer = template ? structuredClone(template) : { id: row.layer, select: structuredClone(row.select), effect: PLAIN_CLIP, params: gainDefault() };
  if (layersAndStages(layers).some((x) => x.id === back.id)) back.id = fresh;
  layers.push(back);
  return back;
}

/** Ids a new layer may not take: every layer and stage on either leg. */
function takenIds(): Set<string> {
  const st = useStore.getState();
  return new Set([st.sceneJson, st.liveSceneJson].flatMap((j) => layersAndStages(parseScene(j)?.layers ?? []).map((b) => b.id)));
}

// ---------- the scene edits ----------

/**
 * Put a clip on layer `b`, replacing what it played: into its first filter when it
 * has a chain, else its own `image`. How it plays is the clip's: its settings, else
 * the defaults, never what the previous clip was set to. An author's own clip effect
 * is the one exception: a slot with no settings keeps that layer's placement and rate.
 */
function playClipInto(b: Layer, { path, settings }: Playable) {
  clearSource(b);
  if (b.stages?.length) {
    b.stages[0].params = { ...(b.stages[0].params ?? {}), image: imageParam(path, settings) };
    return;
  }
  if (!takesClip(b)) {
    // An effect that makes its own picture: the row's clip takes its place.
    b.effect = PLAIN_CLIP;
    b.params = { ...gainDefault(), image: imageParam(path, settings) };
    return;
  }
  const prev = b.params?.image && typeof b.params.image === 'object' ? b.params.image : {};
  const image = settings || b.effect === PLAIN_CLIP ? imageParam(path, settings) : { ...imageParam(path), placement: prev.placement ?? 'region', rate: prev.rate ?? 1 };
  b.params = { ...(b.params ?? {}), image };
}

/** Play a generator into layer `b`: its chain's source stage (`gen_<id>`), so every
 *  effect on the layer keeps working; a plain layer plays it through `videoClip`.
 *  Already running elsewhere, it moves, current dials and all (the slot's copy trails
 *  them); else it starts from the dials the slot remembers. */
function playGeneratorInto(s: Scene, b: Layer, slot: Playable) {
  const id = generatorLayerId(slot.path);
  const running = layersAndStages(s.layers ?? []).find((x) => x.id === id && runsGenerator(x));
  const source: Stage = { id, effect: running?.effect ?? slot.generator, params: structuredClone(running?.params ?? slot.params ?? {}) };
  // Off wherever it ran: a stage, or a layer of its own (the old shape).
  s.layers = (s.layers ?? []).filter((x) => x === b || !(x.id === id && runsGenerator(x)));
  for (const x of s.layers) {
    if (!x.stages?.some((st) => st.id === id)) continue;
    x.stages = x.stages.filter((st) => st.id !== id);
    if (!x.stages.length) delete x.stages;
  }
  clearSource(b);
  if (!takesClip(b)) {
    b.effect = PLAIN_CLIP;
    b.params = gainDefault();
  }
  b.stages = [source, ...(b.stages ?? [])];
}

/** Take `path` (everything, without one) off layer `b`; it stays, dark. A layer that
 *  was a deck generator itself (the old shape) goes. */
function stopOn(s: Scene, layer: string, path?: string) {
  const b = s.layers?.find((x) => x.id === layer);
  if (!b) return;
  const played = [...(b.stages ?? []), b].map(playedBy);
  if (!played.some((p) => p != null && (path == null || p === path))) return;
  if (runsGenerator(b)) s.layers = s.layers!.filter((x) => x !== b);
  else clearSource(b);
}

/** Put a slot on a row, replacing what its layer played. Returns the layer id.
 *  `fresh`: the id an old-shape generator layer takes. */
function playOn(s: Scene, slot: Playable, row: RowRef, template: Layer | null, fresh: string): string {
  const b = rowLayerIn(s, row, template, fresh);
  unwrapGeneratorLayer(b, fresh);
  if (slot.generator) playGeneratorInto(s, b, slot);
  else playClipInto(b, slot);
  return b.id;
}

/** The row's layer as the other leg (or this one) has it: what a fire brings to a leg
 *  that doesn't have it yet. */
function templateFor(row: RowRef): Layer | null {
  const st = useStore.getState();
  for (const json of [st.sceneJson, st.liveSceneJson]) {
    const b = parseScene(json)?.layers?.find((x) => x.id === row.layer);
    if (b) return b;
  }
  return null;
}

/** One scene write, through sceneCommit like every other: on the aimed leg, the draft
 *  alone (`draftOnly`), or one `leg` whatever the aim. The layer `edit` returns becomes
 *  the selection (the row playing is the row you're on), except on a `leg` write. */
function commitEdit(edit: (s: Scene) => string | void, draftOnly = false, leg?: LegName): string {
  let playing = '';
  const run = (s: Scene) => {
    playing = edit(s) ?? '';
    return s;
  };
  if (leg) commitOnLeg(run, leg);
  else (draftOnly ? commitDraftMutation : commitSceneMutation)(run);
  const st = useStore.getState();
  if (playing && !leg) {
    st.setSelectedRegionId(null);
    st.setSelectedGroupId(null);
    st.setSelectedLayerId(playing);
  }
  return playing;
}

// ---------- what the deck calls ----------

/** Play a slot on a row on the aimed leg (`actions.ts::fireSlot` / `cueSlot` set the
 *  aim), or on `leg` without touching the aim or the selection (row auto-pilot). Returns the layer it plays on: the row's, or a new id when the row's layer
 *  was an old-shape generator layer (its deck row follows, `decks.ts::followLayer`);
 *  '' when the scene couldn't be edited. */
export function playSlot(slot: Playable, row: RowRef, leg?: LegName): string {
  const template = templateFor(row);
  const fresh = uniqueId(`clip_${rowOfSelect(row.select) ?? row.layer}`, takenIds());
  return commitEdit((s) => playOn(s, slot, row, template, fresh), false, leg);
}

/** Stop `path` on a row on the aimed leg — or whatever it plays, without a path (the
 *  row's ■). `draftOnly`: never the wall, whatever the aim (deck housekeeping). */
export function stopSlot(layer: string, path?: string, draftOnly = false) {
  const json = draftOnly ? useStore.getState().sceneJson : roomSceneJson();
  if (plays(layer, path, json)) commitEdit((s) => stopOn(s, layer, path), draftOnly);
}

/** A slot was re-filed from row `from` to row `to` (null: a row that can't play).
 *  If it plays on `from` it now plays on `to` instead. If it doesn't, nothing
 *  changes: filing a clip away never starts it. */
export function refileSlot(slot: Playable, from: string, to: RowRef | null) {
  if (!plays(from, slot.path)) return;
  const template = to && templateFor(to);
  const fresh = uniqueId(`clip_${to ? rowOfSelect(to.select) ?? to.layer : 'layer'}`, takenIds());
  commitEdit((s) => {
    // Off first: a generator moving rows starts from its running dials either way.
    const id = to ? playOn(s, slot, to, template ?? null, fresh) : undefined;
    if (from !== id) stopOn(s, from, slot.path);
    return id;
  });
}

/** A clip's settings changed: if it plays on `layer` on the room's leg, it follows at
 *  once (through sceneCommit, so a slider drag coalesces). The stream carries over:
 *  position holds, nothing restarts. */
export function applyClipSettings(clip: string, layer: string, settings: ClipSettings) {
  if (!plays(layer, clip)) return;
  commitSceneMutation((s: Scene) => {
    const b = s.layers?.find((x) => x.id === layer);
    for (const x of b ? [b, ...(b.stages ?? [])] : []) {
      if (playedBy(x) !== clip) continue;
      x.params = { ...x.params, image: imageParam(clip, settings) };
    }
    return s;
  });
}

/** A file replaced another in its slot (smoothed, or back to the original): what
 *  plays it on the room's leg follows, keeping its settings. */
export function swapClipInScene(from: string, to: string) {
  const hit = (b: Layer | Stage) => playedBy(b) === from;
  if (!layersAndStages(parseScene(roomSceneJson())?.layers ?? []).some(hit)) return;
  commitSceneMutation((s: Scene) => {
    for (const b of layersAndStages(s.layers ?? [])) {
      const own = findLayerOrStage(s, b.id);
      if (own && hit(own)) own.params = { ...own.params, image: { ...own.params!.image, clip: to } };
    }
    return s;
  });
}

/** The layer or stage of `layer`'s chain that plays a clip (that slot `path`, when
 *  given), for its transport; or null. */
export function clipPlayerOf(sceneJson: string, layer: string, path?: string): string | null {
  const b = parseScene(sceneJson)?.layers?.find((x) => x.id === layer);
  const x = b && [...(b.stages ?? []), b].find((y) => typeof y.params?.image?.clip === 'string' && (path == null || playedBy(y) === path));
  return x ? x.id : null;
}
