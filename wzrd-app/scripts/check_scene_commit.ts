// A wall edit the engine refuses (state/sceneCommit.ts): the real commit path and
// store, with only the engine faked (`api/ipc`). `node scripts/check_scene_commit.ts`
// (node ≥ 22.18 strips the types); `test.py mcp` runs it beside check_rules.ts.
//
// The contract: TAKE is armed when the draft differs from the wall (`actions.ts::
// designDiffers`), so after a refused wall edit both must hold what they held before
// it: the wall as the engine still plays it, the draft without the edit's copy.
import { register } from 'node:module';

register(
  'data:text/javascript,' +
    encodeURIComponent(
      'export async function resolve(s, c, next) {' +
        // The engine: every call the commit path makes goes to globalThis.engine.
        "  if (/\\/api\\/ipc(\\.ts)?$/.test(s)) return { shortCircuit: true, url: 'data:text/javascript,' + encodeURIComponent(" +
        "    ['liveLoad', 'sceneLoad', 'sceneGetState', 'writeSceneFile'].map((f) => `export const ${f} = (...a) => globalThis.engine.${f}(...a);`).join('\\n')) };" +
        // history.ts names its entries through these two; the real modules pull in the hub.
        "  if (/\\/decks(\\.ts)?$/.test(s)) return { shortCircuit: true, url: 'data:text/javascript,export const layerName = (id) => id;' };" +
        "  if (/\\/effectLibrary(\\.ts)?$/.test(s)) return { shortCircuit: true, url: 'data:text/javascript,export const effectLabel = (e) => String(e);' };" +
        "  if (/^\\.\\.?\\//.test(s) && !/\\.[a-z]+$/.test(s)) { try { return await next(s + '.ts', c); } catch {} }" +
        '  return next(s, c);' +
        '}',
    ),
);

const g = globalThis as any;
g.window = globalThis;
g.requestAnimationFrame = (f: () => void) => setTimeout(f, 16);
g.cancelAnimationFrame = (id: any) => clearTimeout(id);

const { useStore } = await import('../src/state/store.ts');
const commit = await import('../src/state/sceneCommit.ts');
const { canonical } = await import('../src/state/scene.ts');
const history = await import('../src/state/history.ts');

const scene = (effect: string, dial = 0) => JSON.stringify({ version: 1, layers: [{ id: 'a', select: { region: 'r1' }, effect, params: { amount: dial } }] }, null, 2);
const settle = () => new Promise((r) => setTimeout(r, 400));

/** JSON.parse calls, counted: what a refusal costs the UI thread, without timing it. */
let parses = 0;
const realParse = JSON.parse;
JSON.parse = ((...a: Parameters<typeof JSON.parse>) => (parses++, realParse(...a))) as typeof JSON.parse;
/** The parses a refusal made (from its throw until the next task), set by the engine. */
let refusalParses = -1;

/** A fake engine: the draft takes everything; the wall refuses an effect in `refused`,
 *  or every load while `failAll` (a timeout); a wall load takes `delay` ms. */
function engine(refused: string[], delay = 30) {
  let wall = '';
  const e = {
    failAll: false,
    get wall() {
      return wall;
    },
    set wall(t: string) {
      wall = t;
    },
    sceneLoad: async () => ({}),
    writeSceneFile: async () => {},
    sceneGetState: async () => ({ json: wall }),
    liveLoad: async (t: string) => {
      await new Promise((r) => setTimeout(r, delay));
      const fx = realParse(t).layers.map((l: any) => l.effect);
      const why = e.failAll ? 'live.load timed out' : fx.some((f: string) => refused.includes(f)) ? 'shader failed to compile' : null;
      if (!why) return void (wall = t);
      parses = 0;
      setTimeout(() => (refusalParses = parses));
      throw new Error(why);
    },
  };
  return e;
}

/** The show room aimed at the wall, draft == wall == `start`. */
function aimedAtWall(start: string, refused: string[], delay = 30) {
  const e = engine(refused, delay);
  e.wall = start;
  g.engine = e;
  useStore.setState({ route: 'show', aim: 'wall', deck: { two_leg: true } as any, sceneJson: start, liveSceneJson: start, toasts: [] } as any);
  history.resetHistory(start);
  return e;
}

let bad = 0;
let n = 0;
function expect(name: string, got: unknown, want: unknown) {
  n++;
  if (got !== want) {
    bad++;
    console.error(`${name}\n  got  ${String(got)}\n  want ${String(want)}`);
  }
}
const same = (a: string, b: string) => canonical(a) === canonical(b);
const setEffect = (fx: string) => (s: any) => {
  s.layers[0].effect = fx;
};
const setDial = (v: number) => (s: any) => {
  s.layers[0].params.amount = v;
};

/** Both legs (store and engine) hold `want`. */
function bothHold(name: string, e: { wall: string }, want: string) {
  const st = useStore.getState();
  expect(`${name}: wall`, same(e.wall, want) && same(st.liveSceneJson, want), true);
  expect(`${name}: draft`, same(st.sceneJson, want), true);
}

// 1. A refused effect switch on the wall: the draft drops its copy, TAKE stays unarmed.
// 2. The same with a dial moved on the wall while the switch was on its way: built on the
//    refused scene, it goes too.
for (const [name, alsoDial] of [['refused', false], ['refused + queued dial', true]] as const) {
  const e = aimedAtWall(scene('blur'), ['broken']);
  commit.commitSceneMutationNow(setEffect('broken'));
  if (alsoDial) commit.commitSceneMutation(setDial(0.5));
  await settle();
  bothHold(name, e, scene('blur'));
}

// 3. An accepted wall edit stays on both legs (the draft copy is what keeps a later TAKE
//    from undoing it), and a refused one after it takes back only itself.
{
  const e = aimedAtWall(scene('blur'), ['broken']);
  commit.commitSceneMutationNow(setEffect('glow'));
  await settle();
  bothHold('accepted', e, scene('glow'));
  commit.commitSceneMutationNow(setEffect('broken'));
  await settle();
  bothHold('accepted, then refused', e, scene('glow'));
}

// 4. A cue edited in the draft while the refused wall edit was out: the cue stays, the
//    refused effect still leaves (only what the refused edit changed is taken back).
{
  const e = aimedAtWall(scene('blur'), ['broken']);
  commit.commitSceneMutationNow(setEffect('broken'));
  useStore.setState({ aim: 'cue' } as any);
  commit.commitSceneMutationNow(setDial(0.25));
  await settle();
  expect('refused, cue edited since: draft keeps the cue', same(useStore.getState().sceneJson, scene('blur', 0.25)), true);
  expect('refused, cue edited since: wall', same(e.wall, scene('blur')), true);
}

const withBpm = (text: string, bpm: number) => JSON.stringify({ ...JSON.parse(text), transport: { bpm } }, null, 2);
const cueLayer = { id: 'cue', select: { region: 'r2' }, effect: 'glow', params: {} };
const withCue = (text: string) => {
  const s = JSON.parse(text);
  s.layers.push(cueLayer);
  return JSON.stringify(s, null, 2);
};

// 5. A draft-only write (tap tempo) while the refused wall edit was out: the BPM stays,
//    the refused effect leaves the draft, so TAKE isn't armed with it.
{
  const e = aimedAtWall(scene('blur'), ['broken']);
  commit.commitSceneMutationNow(setEffect('broken'));
  commit.commitDraftMutation((s: any) => {
    s.transport = { bpm: 128 };
  });
  await settle();
  const st = useStore.getState();
  expect('refused, BPM tapped since: draft', same(st.sceneJson, withBpm(scene('blur'), 128)), true);
  expect('refused, BPM tapped since: wall', same(e.wall, scene('blur')), true);
}

// 6. A cue layer added between a refused wall edit and a wall dial queued behind it: the
//    effect and the dial (built on the refused scene) leave, the cue layer stays.
{
  const e = aimedAtWall(scene('blur'), ['broken']);
  commit.commitSceneMutationNow(setEffect('broken'));
  useStore.setState({ aim: 'cue' } as any);
  commit.commitDraftMutation((s: any) => {
    s.layers.push(cueLayer);
  });
  useStore.setState({ aim: 'wall' } as any);
  commit.commitSceneMutation(setDial(0.5));
  await settle();
  expect('refused, cue layer between two wall edits: draft keeps it', same(useStore.getState().sceneJson, withCue(scene('blur'))), true);
  expect('refused, cue layer between two wall edits: wall', same(e.wall, scene('blur')), true);
}

// 7. Undo right after a refusal takes back the operator's own last edit (the BPM), and
//    never puts the refused effect back into the draft.
{
  aimedAtWall(scene('blur'), ['broken']);
  commit.commitSceneMutationNow(setEffect('broken'));
  await new Promise((r) => setTimeout(r, 0)); // the next task: its own undo step
  commit.commitDraftMutation((s: any) => {
    s.transport = { bpm: 128 };
  });
  await settle();
  history.undo();
  await settle();
  expect('refused, then undo: draft', same(useStore.getState().sceneJson, scene('blur')), true);
}

// 8. A refusal after a long wall drag (a load in flight for seconds: a long probe, a
//    timeout): 300 wall writes with 4 cue edits between them, each its own undo step. The
//    take-back must stay a handful of parses (a frame is ~100 of a big scene), not one
//    per tracked write times every undo step.
{
  const e = aimedAtWall(scene('blur'), ['broken'], 300);
  commit.commitSceneMutationNow(setEffect('broken'));
  for (let i = 1; i <= 300; i++) {
    commit.commitSceneMutation(setDial(i / 300));
    if (i % 60 === 0) {
      useStore.setState({ aim: 'cue' } as any);
      commit.commitDraftMutation((s: any) => void (s.layers[0].params[`c${i}`] = i));
      useStore.setState({ aim: 'wall' } as any);
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  refusalParses = -1;
  await new Promise((r) => setTimeout(r, 800));
  const cues = Object.fromEntries([60, 120, 180, 240, 300].map((i) => [`c${i}`, i]));
  const want = JSON.stringify({ version: 1, layers: [{ id: 'a', select: { region: 'r1' }, effect: 'blur', params: { amount: 0, ...cues } }] });
  expect('refused after a long wall drag: draft keeps the cues, drops the drag', same(useStore.getState().sceneJson, want), true);
  expect('refused after a long wall drag: wall', same(e.wall, scene('blur')), true);
  expect(`refused after a long wall drag: parses ${refusalParses} <= 60`, refusalParses >= 0 && refusalParses <= 60, true);
}

// 9. A cue step on a dial, then a refused wall edit that writes back the value the cue
//    replaced: the draft keeps the cue, and the cue step stays in undo (⌘Z returns 0.5).
{
  const e = aimedAtWall(scene('blur', 0.5), []);
  useStore.setState({ aim: 'cue' } as any);
  commit.commitDraftMutation(setDial(0.3));
  const realNow = Date.now;
  Date.now = () => realNow() + 5000; // past the undo merge window: the wall edit is its own step
  useStore.setState({ aim: 'wall' } as any);
  e.failAll = true;
  commit.commitSceneMutationNow(setDial(0.5));
  await settle();
  Date.now = realNow;
  expect('refused wall dial over a cue step: draft keeps the cue', same(useStore.getState().sceneJson, scene('blur', 0.3)), true);
  history.undo();
  await settle();
  expect('refused wall dial over a cue step: undo takes the cue back', same(useStore.getState().sceneJson, scene('blur', 0.5)), true);
}

// 10. A refused effect pick replaces the layer's dials (actions.ts::switchLayerEffect); a
//     cue moves one of the new effect's dials while it is out. The effect and its dials
//     come back as one: no old effect with a dial only the refused one has.
{
  const e = aimedAtWall(scene('blur'), ['broken'], 200);
  commit.commitSceneMutationNow((s: any) => {
    s.layers[0].effect = 'broken';
    s.layers[0].params = { k: 0 };
  });
  await new Promise((r) => setTimeout(r, 0));
  useStore.setState({ aim: 'cue' } as any);
  commit.commitDraftMutation((s: any) => void (s.layers[0].params.k = 0.7));
  await new Promise((r) => setTimeout(r, 600));
  bothHold('refused effect pick, its new dial cued since', e, scene('blur'));
}

// The take-back rule itself (scene.ts::takeBack) on what the cases above don't reach:
// layers by id, not position; a chain's stages; a reorder.
{
  const { takeBack } = await import('../src/state/scene.ts');
  const L = (id: string, effect = 'blur', extra: object = {}) => ({ id, effect, ...extra });
  const tb = (cur: unknown, before: unknown, after: unknown) => JSON.stringify(takeBack(cur, before, after));
  const is = (name: string, got: string, want: unknown) => expect(`takeBack: ${name}`, got, JSON.stringify(want));
  // The edit removed b; a cue layer c arrived since: b returns after a, c stays.
  is('removed layer returns', tb({ layers: [L('a'), L('c')] }, { layers: [L('a'), L('b')] }, { layers: [L('a')] }), { layers: [L('a'), L('b'), L('c')] });
  // The edit added n: it leaves; a cue edit since on a stays.
  is('added layer leaves', tb({ layers: [L('a', 'glow'), L('n')] }, { layers: [L('a')] }, { layers: [L('a'), L('n')] }), { layers: [L('a', 'glow')] });
  // The edit added n and the operator cued a dial on it since: kept as cued.
  const cued = L('n', 'x', { params: { k: 1 } });
  is('added layer edited since stays', tb({ layers: [L('a'), cued] }, { layers: [L('a')] }, { layers: [L('a'), L('n', 'x')] }), { layers: [L('a'), cued] });
  // An effect appended to a's chain leaves; a dial moved on its first stage since stays.
  const st = (id: string, k = 0) => ({ id, effect: id, params: { k } });
  is(
    'chain stage leaves, other stage keeps its dial',
    tb({ layers: [L('a', 'blur', { stages: [st('s1', 9), st('s2')] })] }, { layers: [L('a', 'blur', { stages: [st('s1')] })] }, { layers: [L('a', 'blur', { stages: [st('s1'), st('s2')] })] }),
    { layers: [L('a', 'blur', { stages: [st('s1', 9)] })] }
  );
  // An effect swap that kept the dials: the effect goes back, a dial cued since stays
  // (the unit only covers dials the swap itself replaced).
  is('effect swap keeping dials: cued dial stays', tb({ layers: [L('a', 'glow', { params: { k: 9 } })] }, { layers: [L('a', 'blur', { params: { k: 1 } })] }, { layers: [L('a', 'glow', { params: { k: 1 } })] }), { layers: [L('a', 'blur', { params: { k: 9 } })] });
  // A reorder the edit made goes back; one made since (the draft's own) is left alone.
  is('reorder taken back', tb({ layers: [L('b'), L('a'), L('c')] }, { layers: [L('a'), L('b'), L('c')] }, { layers: [L('b'), L('a'), L('c')] }), { layers: [L('a'), L('b'), L('c')] });
  is('reorder since kept', tb({ layers: [L('c'), L('a'), L('b')] }, { layers: [L('a'), L('b'), L('c')] }, { layers: [L('b'), L('a'), L('c')] }), { layers: [L('c'), L('a'), L('b')] });
}

// An agent's edit lands on the draft before the desk's own last edit is saved: the older text
// must not reach scene.json, since the engine reloads that file over the agent's edit.
{
  const e = aimedAtWall(scene('plain'), []);
  const saved: string[] = [];
  e.writeSceneFile = (async (t: string) => void saved.push(t)) as any;
  commit.commitDraftMutation(setDial(0.5));
  await settle();
  useStore.getState().setSceneJson(scene('agents_own', 0.5));
  await new Promise((r) => setTimeout(r, 700));
  expect('an agent edit before the save: not overwritten', saved.length, 0);
}

if (bad) process.exit(1);
console.log(`scene commit: ${n} checks ok`);
process.exit(0);
