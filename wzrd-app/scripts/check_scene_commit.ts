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

const scene = (effect: string, dial = 0) => JSON.stringify({ version: 1, layers: [{ id: 'a', select: { region: 'r1' }, effect, params: { amount: dial } }] }, null, 2);
const settle = () => new Promise((r) => setTimeout(r, 400));

/** A fake engine: the draft takes everything; the wall refuses an effect in `refused`. */
function engine(refused: string[]) {
  let wall = '';
  const e = {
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
      await new Promise((r) => setTimeout(r, 30));
      const fx = JSON.parse(t).layers.map((l: any) => l.effect);
      if (fx.some((f: string) => refused.includes(f))) throw new Error('shader failed to compile');
      wall = t;
    },
  };
  return e;
}

/** The show room aimed at the wall, draft == wall == `start`. */
function aimedAtWall(start: string, refused: string[]) {
  const e = engine(refused);
  e.wall = start;
  g.engine = e;
  useStore.setState({ route: 'show', aim: 'wall', deck: { two_leg: true } as any, sceneJson: start, liveSceneJson: start, toasts: [] } as any);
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

// 4. A cue edited in the draft while the refused wall edit was out: the draft isn't the
//    wall edit's any more, so it is left as the operator made it.
{
  aimedAtWall(scene('blur'), ['broken']);
  commit.commitSceneMutationNow(setEffect('broken'));
  useStore.setState({ aim: 'cue' } as any);
  commit.commitSceneMutationNow(setDial(0.25));
  await settle();
  expect('refused, cue edited since: draft keeps the cue', same(useStore.getState().sceneJson, scene('broken', 0.25)), true);
}

if (bad) process.exit(1);
console.log(`scene commit: ${n} checks ok`);
process.exit(0);
