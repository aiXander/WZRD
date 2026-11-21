// Pins the app's small pure rules that used to be copied across modules (needsClip,
// the target helpers, sceneJsonFor, isActiveJob): `node scripts/check_rules.ts`
// (node ≥ 22.18 strips the types). Same pattern as check_deck_rows.ts. The app has no UI tests, so a rule merged into
// one definition gets its outputs pinned here first.
import { register } from 'node:module';

// The app imports its own modules without an extension (Vite resolves them); node
// needs `.ts`, so try that for an extensionless relative import.
register(
  'data:text/javascript,' +
    encodeURIComponent(
      'export async function resolve(s, c, next) {' +
        "  if (/^\\.\\.?\\//.test(s) && !/\\.[a-z]+$/.test(s)) { try { return await next(s + '.ts', c); } catch {} }" +
        '  return next(s, c);' +
        '}',
    ),
);
const scene = await import('../src/state/scene.ts');
const jobStatus = await import('../src/api/jobStatus.ts');

let bad = 0;
let n = 0;
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
function pin<I>(name: string, f: (x: I) => unknown, vectors: [I, unknown][]) {
  for (const [input, want] of vectors) {
    n++;
    const got = f(input);
    if (!same(got, want)) {
      bad++;
      console.error(`${name}(${JSON.stringify(input)})\n  got  ${JSON.stringify(got)}\n  want ${JSON.stringify(want)}`);
    }
  }
}

// needsClip: an effect reads a clip when one of its `image` inputs has no default.
const I = (type: string, def?: unknown) => (def === undefined ? { name: 'x', type } : { name: 'x', type, default: def });
pin('needsClip', (inputs: any) => scene.needsClip(inputs === undefined ? undefined : { inputs }), [
  [undefined, false],
  [[], false],
  [[I('float')], false],
  [[I('image')], true],
  [[I('image', null)], true],
  [[I('image', 'surface')], false],
  [[I('float'), I('image')], true],
  [[I('image', 'surface'), I('image')], true],
  [[I('color'), I('image', 0)], false],
  [[I('image', '')], false],
  [[I('feed')], false],
]);
// An entry without an `inputs` array: the bare rule throws, so `switchLayerEffect` (actions.ts)
// wraps it as `needsClip({ inputs: entry?.inputs ?? [] })`, which reads no clip.
const thrown = (f: () => unknown) => {
  try {
    return f();
  } catch (e) {
    return (e as Error).name;
  }
};
pin('needsClip(entry)', (entry: any) => thrown(() => scene.needsClip(entry)), [[{}, 'TypeError']]);
pin('switchLayerEffect reads', (entry: any) => scene.needsClip({ inputs: entry?.inputs ?? [] }), [
  [{}, false],
  [undefined, false],
  [{ inputs: [I('image')] }, true],
]);

// Targets: a region id, `group:<id>` (a merged group) or `_canvas`.
pin('targetOfSelect', scene.targetOfSelect, [
  [undefined, null],
  [null, null],
  [{}, null],
  [{ canvas: true }, '_canvas'],
  [{ canvas: false, region: 'a' }, 'a'],
  [{ region: 'a' }, 'a'],
  [{ region: '' }, ''],
  [{ region: 3 }, null],
  [{ group: 'g' }, null],
  [{ group: 'g', merge: true }, 'group:g'],
  [{ group: 'g', merge: 'true' }, null],
  [{ group: '', merge: true }, 'group:'],
  [{ all: true }, null],
  [{ canvas: true, region: 'a' }, '_canvas'],
  [{ region: 'a', group: 'g', merge: true }, 'a'],
  [{ group: 'g', each: true }, null],
  ['a', null],
]);
pin('selectForTarget', scene.selectForTarget, [
  ['a', { region: 'a' }],
  ['_canvas', { canvas: true }],
  ['group:g', { group: 'g', merge: true }],
  ['group:', { group: '', merge: true }],
  ['groupx', { region: 'groupx' }],
  ['Group:g', { region: 'Group:g' }],
  ['group:a:b', { group: 'a:b', merge: true }],
  ['', { region: '' }],
]);
pin('targetGroup', scene.targetGroup, [
  ['a', null],
  ['_canvas', null],
  ['group:g', 'g'],
  ['group:', ''],
  ['Group:g', null],
  ['x group:g', null],
]);
pin('groupTarget', scene.groupTarget, [
  ['g', 'group:g'],
  ['', 'group:'],
]);
pin('CANVAS_TARGET', () => scene.CANVAS_TARGET, [[0, '_canvas']]);

// sceneJsonFor: the wall's scene for `live`, the draft's while the wall has none.
pin('sceneJsonFor', ([liveSceneJson, sceneJson, leg]: [string, string, 'live' | 'design']) => scene.sceneJsonFor({ liveSceneJson, sceneJson }, leg), [
  [['', '', 'live'], ''],
  [['', 'd', 'live'], 'd'],
  [['w', 'd', 'live'], 'w'],
  [['w', '', 'live'], 'w'],
  [['', '', 'design'], ''],
  [['', 'd', 'design'], 'd'],
  [['w', 'd', 'design'], 'd'],
  [['w', '', 'design'], ''],
]);

// effectUsers: who runs an effect (the effect delete's wall guard, effectLibrary.ts::deleteEffect):
// a layer's own effect, a chain stage or a master effect, read through parseScene so an
// old file's `bindings` count too.
const usersOf = (json: object) => scene.effectUsers(scene.parseScene(JSON.stringify(json)), 'glow');
pin('effectUsers', usersOf, [
  [{ layers: [{ id: 'a', effect: 'glow' }, { id: 'b', effect: 'blur' }] }, { layers: ['a'], master: false }],
  [{ layers: [{ id: 'a', effect: 'blur', stages: [{ id: 's', effect: 'glow' }] }] }, { layers: ['a'], master: false }],
  [{ layers: [{ id: 'a', effect: 'glow', stages: [{ id: 's', effect: 'glow' }] }] }, { layers: ['a'], master: false }],
  [{ layers: [{ id: 'a', effect: 'blur' }], post: [{ id: 'p', effect: 'glow' }] }, { layers: [], master: true }],
  [{ bindings: [{ id: 'old', select: { tag: 'x' }, effect: 'glow' }] }, { layers: ['old'], master: false }],
  [{ layers: [{ id: 'a', effect: { inline: true, name: 'glow' } }] }, { layers: [], master: false }],
  [{}, { layers: [], master: false }],
]);

// isActiveJob: a hub job still at work (rendering or waiting in its lane).
pin('isActiveJob', (status: string) => jobStatus.isActiveJob({ status }), [
  ['queued', true],
  ['running', true],
  ['done', false],
  ['failed', false],
  ['cancelled', false],
  ['lost', false],
  ['', false],
]);

// BLACKOUT (B, pressed twice) and FLASH (F held, then released) in every order, from a
// master at 0.8: the level after each key, as `actions.ts` sets it. Once both are let go
// the master is where it started; while both are on, the last press shows.
const brightness = await import('../src/state/brightness.ts');
pin('brightnessKey', (keys: string) => {
  let mem = brightness.NO_BRIGHTNESS_KEYS;
  let level = 0.8;
  const seen: number[] = [];
  for (const k of keys.split(' ')) {
    const r = brightness.brightnessKey(mem, level, k === 'B' ? 'blackout' : k === 'F' ? 'flash-down' : 'flash-up');
    mem = r.keys;
    if (r.set != null) level = r.set;
    seen.push(level);
  }
  return seen;
}, [
  ['B B F f', [0, 0.8, 1.5, 0.8]],
  ['F f B B', [1.5, 0.8, 0, 0.8]],
  ['B F f B', [0, 1.5, 0, 0.8]],
  ['F B B f', [1.5, 0, 1.5, 0.8]],
  ['B F B f', [0, 1.5, 1.5, 0.8]],
  ['F B f B', [1.5, 0, 0, 0.8]],
  // B toggled more often under one held F; a held F's key repeat changes nothing.
  ['F B B B f B', [1.5, 0, 1.5, 0, 0, 0.8]],
  ['F F f f', [1.5, 1.5, 0.8, 0.8]],
]);
// FREEZE's toggle (speed): to 0 remembering, back; at 0 with nothing remembered, 1.
pin('toggledOff', ([remembered, now]: [number | null, number]) => brightness.toggledOff(remembered, now), [
  [[null, 0.8], { remembered: 0.8, set: 0 }],
  [[0.8, 0], { remembered: null, set: 0.8 }],
  [[null, 0], { remembered: null, set: 1 }],
]);

// A TAKE never raises a turned-down crowd (actions.ts::holdCrowdDown): live adopts the
// draft's pins at the swap, so a draft reader brighter than the wall's is capped first.
const reads = (...ids: string[]) =>
  JSON.stringify({ layers: [...ids.map((id) => ({ id, select: { all: true }, effect: 'videoClip', params: { image: { feed: 'crowd' } } })), { id: 'clip', select: { all: true }, effect: 'videoClip', params: {} }] });
pin('crowdCaps', ([wall, live, draft, design]: [string, any, string, any]) => scene.crowdCaps(wall, live, draft, design), [
  // The bug: the wall turned down, the draft's reader without a pin of its own.
  [[reads('r'), { r: { '@opacity': 0 } }, reads('r'), {}], [['r', 0]]],
  [[reads('r'), { r: { '@mute': 1 } }, reads('r'), {}], [['r', 0]]],
  // A stale higher pin on the draft; a new reader id (the Console re-added it) on the same feed.
  [[reads('r'), { r: { '@opacity': 0.2 } }, reads('r'), { r: { '@opacity': 0.9 } }], [['r', 0.2]]],
  [[reads('r'), { r: { '@opacity': 0.2 } }, reads('r2'), {}], [['r2', 0.2]]],
  // Lowering still TAKEs; a crowd up on the wall, or not on the wall at all, caps nothing.
  [[reads('r'), { r: { '@opacity': 0.5 } }, reads('r'), { r: { '@opacity': 0.1 } }], []],
  [[reads('r'), {}, reads('r'), { clip: { '@opacity': 1 } }], []],
  [[reads(), {}, reads('r'), {}], []],
]);

if (bad) process.exit(1);
console.log(`rules: ${n} vectors ok`);
