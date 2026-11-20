// What a deck tile plays, one mark each, shared by the deck tiles (`ClipGrid.tsx`)
// and the FX stack's source line (`FxStack.tsx`), so the same thing reads the same:
// - clip: a video file (grey CLIP chip, ▶);
// - gen: a generator, a shader making its own picture (violet GEN chip, ✦);
// - fx: an effect tile, a clip effect baked over one clip (`params.image`), so it plays
//   that effect over that clip (green FX chip, ⧉).

import { needsClip } from '../state/scene';
import { useStore } from '../state/store';

export type TileKind = 'clip' | 'gen' | 'fx';

/** A slot's kind from its `generator` (null = a clip). */
export function useTileKind(generator: string | null): TileKind {
  return useStore((s) => (generator == null ? 'clip' : needsClip(s.catalog[generator]) ? 'fx' : 'gen'));
}

export const KIND_CHIP: Record<TileKind, string> = { clip: 'CLIP', gen: 'GEN', fx: 'FX' };
export const KIND_GLYPH: Record<TileKind, string> = { clip: '▶', gen: '✦', fx: '⧉' };
/** The glyph's / name's colour. */
export const KIND_TEXT: Record<TileKind, string> = { clip: 'text-fg3', gen: 'text-accent-violet', fx: 'text-accent-green' };
export const KIND_CHIP_BG: Record<TileKind, string> = { clip: 'bg-fg3 text-black', gen: 'bg-accent-violet text-black', fx: 'bg-accent-green text-black' };
export const KIND_BORDER: Record<TileKind, string> = {
  clip: 'border-line hover:border-line2',
  gen: 'border-accent-violet/55 hover:border-accent-violet/90',
  fx: 'border-accent-green/55 hover:border-accent-green/90',
};
export const KIND_TITLE: Record<TileKind, string> = {
  clip: 'Clip: a video file',
  gen: 'Generator: a live shader making its own picture, so the agent can rework its code',
  fx: 'Effect tile: a clip effect baked over one clip (named after “over”), played as one tile',
};

/** A clip path as a short name (no folder, no extension). */
export const shortClipName = (path: string) => path.split('/').pop()!.replace(/\.[^.]+$/, '');

/** The clip an effect tile runs over (`params.image.clip`), or null. */
export function fxClipOf(params: Record<string, unknown> | undefined): string | null {
  const image = params?.image as { clip?: unknown } | undefined;
  return image && typeof image.clip === 'string' && image.clip ? image.clip : null;
}
