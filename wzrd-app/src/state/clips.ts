// The two scene writes a deck slot makes on DESIGN (gig C5, studio D1): put
// a clip on a target's layer, or stop it. The decks themselves (which clips
// sit in which row) live in `state/decks.ts`.
//
// A target is a region id or `group:<id>` (the group as one surface,
// `state/scene.ts`). Semantics, one rule: a row is a radio group — each target
// plays at most one deck clip on DESIGN. Click an idle clip = it replaces
// whatever the target played; click the playing one again (or the row's ■
// slot) = stop. Rows are independent: a group's clip and a member's own clip
// play at once and their light adds; neither stops the other.

import { commitSceneMutation } from './sceneCommit';
import { inputsFor, parseScene, selectForTarget, targetOfSelect, uniqueId, type Layer } from './scene';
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

/** The `image` param for a clip with these settings. */
function imageParam(clip: string, s: ClipSettings = {}): Record<string, unknown> {
  const { gain: _gain, ...rest } = s;
  return { clip, placement: 'region', rate: 1, ...rest };
}

/** target → clip paths its layers play, in one leg's scene. Only layers aimed
 *  exactly at that target count (a plain group layer lights its members one by
 *  one, so it isn't "this row's clip"). */
export function clipsByTarget(sceneJson: string): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const b of parseScene(sceneJson)?.layers ?? []) {
    const target = targetOfSelect(b.select);
    const clip = b.params?.image?.clip;
    if (target != null && typeof clip === 'string') (out[target] ??= []).push(clip);
  }
  return out;
}

/**
 * Put `clip` on `target` in DESIGN (C5), through sceneCommit like every
 * scene write: set `image.clip` on the target's first layer whose effect
 * declares an `image` input (keeping its placement/rate), else add
 * `clip_<target>` playing it through the built-in `videoClip`. Returns the
 * layer id. Taking it live stays the operator's TAKE; stopClip is the reverse.
 *
 * How it plays is the clip's: `settings`, else the defaults — never what the
 * previous clip on this row was set to. An author's own effect is the one
 * exception: a slot with no settings keeps that layer's placement and rate.
 */
export function bindClip(clip: string, target: string, settings?: ClipSettings): string {
  const { catalog } = useStore.getState();
  // An effect that reads the surface by itself isn't a clip slot: a clip gets its own layer.
  const hasImage = (b: Layer) => inputsFor(b.effect, catalog).some((i) => i.type === 'image' && i.default == null);
  let id = '';
  commitSceneMutation((s) => {
    s.layers = s.layers ?? [];
    const layer = s.layers.find((b: Layer) => targetOfSelect(b.select) === target && hasImage(b));
    if (layer) {
      const prev = layer.params?.image && typeof layer.params.image === 'object' ? layer.params.image : {};
      const image =
        settings || layer.effect === 'videoClip'
          ? imageParam(clip, settings)
          : { ...imageParam(clip), placement: prev.placement ?? 'region', rate: prev.rate ?? 1 };
      layer.params = {
        ...(layer.params ?? {}),
        image,
        ...(settings?.gain != null ? { gain: settings.gain } : {}),
      };
      id = layer.id;
    } else {
      id = uniqueId(`clip_${target}`, new Set(s.layers.map((b: Layer) => b.id)));
      const gain = catalog.videoClip?.inputs.find((i) => i.name === 'gain')?.default;
      s.layers.push({
        id,
        select: selectForTarget(target),
        effect: 'videoClip',
        params: {
          image: imageParam(clip, settings),
          ...(settings?.gain != null ? { gain: settings.gain } : gain != null ? { gain: Number(gain) } : {}),
        },
      });
    }
    return s;
  });
  // The clip's row is the selection now, not an earlier region or group pick.
  const st = useStore.getState();
  st.setSelectedRegionId(null);
  st.setSelectedGroupId(null);
  st.setSelectedLayerId(id);
  return id;
}

/** A clip's settings changed: if it plays on `target` on DESIGN, it follows at
 *  once (through sceneCommit, so a slider drag coalesces). The stream carries
 *  over: position holds, nothing restarts. The wall follows at TAKE. */
export function applyClipSettings(clip: string, target: string, settings: ClipSettings) {
  const hit = (b: Layer) => targetOfSelect(b.select) === target && b.params?.image?.clip === clip;
  if (!parseScene(useStore.getState().sceneJson)?.layers?.some(hit)) return;
  commitSceneMutation((s) => {
    for (const b of (s.layers ?? []) as Layer[]) {
      if (!hit(b)) continue;
      b.params = {
        ...b.params,
        image: imageParam(clip, settings),
        ...(settings.gain != null ? { gain: settings.gain } : {}),
      };
    }
    return s;
  });
}

/**
 * Stop what `target` plays on DESIGN — `clip` only, or any clip when
 * omitted (the row's ■ slot). Through sceneCommit like every scene write.
 * "Stop" keeps an author's work: a built-in `videoClip` layer exists only
 * to show its clip, so it goes (the next click recreates it); any other
 * effect with an `image` input just loses its `image` param (C5: an absent
 * image samples transparent) and keeps every other setting. Returns how
 * many layers changed. Like bindClip, the wall keeps playing until TAKE.
 */
export function stopClip(target: string, clip?: string): number {
  const st = useStore.getState();
  const hits = (parseScene(st.sceneJson)?.layers ?? []).filter((b) => {
    const c = b.params?.image?.clip;
    return targetOfSelect(b.select) === target && typeof c === 'string' && (clip == null || c === clip);
  });
  if (hits.length === 0) return 0;
  const ids = new Set(hits.map((b) => b.id));
  const removed = new Set(hits.filter((b) => b.effect === 'videoClip').map((b) => b.id));
  commitSceneMutation((s) => {
    s.layers = (s.layers ?? []).filter((b: Layer) => !removed.has(b.id));
    for (const b of s.layers as Layer[]) {
      if (ids.has(b.id) && b.params) {
        const { image: _drop, ...rest } = b.params;
        b.params = rest;
      }
    }
    return s;
  });
  if (st.selectedLayerId && removed.has(st.selectedLayerId)) st.setSelectedLayerId(null);
  return hits.length;
}
