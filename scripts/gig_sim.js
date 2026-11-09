// fallow-ignore-file unused-file
// fallow-ignore-file unresolved-import
// Installed into the running app's webview by scripts/gig_sim.py (devport
// webview_eval): `window.__gig`, a thin handle on the operator's own actions
// (state/actions.ts, state/decks.ts) so a simulated gig drives exactly the
// code paths a real operator's clicks do. Every call reports through
// /__shell/cmd/debug_log as `[webview] gig …` lines in the app log.
(async () => {
  const A = await import('/src/state/actions.ts');
  const D = await import('/src/state/decks.ts');
  const { useStore } = await import('/src/state/store.ts');
  const log = (msg) =>
    fetch('/__shell/cmd/debug_log', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ msg: 'gig ' + msg }),
    }).catch(() => {});
  const doc = () => D.useDecks.getState().doc;
  const deck = (name) => doc().decks.find((d) => d.name === name);
  // Every playable slot in the show, any deck: [{deck, row, slot}]
  const all = () =>
    doc().decks.flatMap((d) =>
      Object.entries(d.rows).flatMap(([row, slots]) =>
        slots.filter(Boolean).map((slot) => ({ deck: d.name, row, slot })),
      ),
    );
  const pick = (list, r) => list[Math.floor(r * list.length) % list.length];
  const run = (name, f) => {
    try {
      const out = f();
      log(`${name} ok ${typeof out === 'string' ? out : ''}`);
      return out;
    } catch (e) {
      log(`${name} ERR ${e}`);
      return null;
    }
  };
  // Fallback webview frame probe for builds without the frameMonitor module:
  // rAF intervals since the last report, logged as `gig raf {...}`.
  let ivs = [], last = 0;
  const tick = (t) => { if (last) ivs.push(t - last); last = t; requestAnimationFrame(tick); };
  if (!window.__gigRaf) { window.__gigRaf = true; requestAnimationFrame(tick); }
  const rafReport = () => {
    const a = ivs.sort((x, y) => x - y); ivs = [];
    const q = (p) => (a.length ? +a[Math.min(a.length - 1, Math.floor(p * a.length))].toFixed(1) : null);
    log('raf ' + JSON.stringify({ t: Date.now(), n: a.length, p50: q(0.5), p95: q(0.95), max: a.length ? +a[a.length - 1].toFixed(1) : null, over50: a.filter((x) => x > 50).length }));
  };
  window.__gig = {
    rafReport,
    summary: () => doc().decks.map((d) => [d.name, Object.fromEntries(Object.entries(d.rows).map(([k, v]) => [k, v.filter(Boolean).length]))]),
    // Fire / cue a random slot (r in [0,1)) of `kind` ('clip' | 'gen' | 'any') onto `row`.
    fire: (row, r, kind = 'any') =>
      run(`fire ${row}`, () => {
        const s = pick(all().filter((x) => kind === 'any' || (kind === 'gen') === !!x.slot.generator), r).slot;
        A.fireSlot(s, row, false);
        return s.path.slice(-40);
      }),
    cue: (row, r, kind = 'any') =>
      run(`cue ${row}`, () => {
        const s = pick(all().filter((x) => kind === 'any' || (kind === 'gen') === !!x.slot.generator), r).slot;
        A.cueSlot(s, row, false);
        return s.path.slice(-40);
      }),
    take: (now = true) => run('take', () => (A.take({ now }), 'sent')),
    clear: () => run('clearCues', () => (A.clearCues(), '')),
    deck: (name) => run(`deck ${name}`, () => D.setActive(name)),
    deckAt: (r) => run('deckAt', () => { const n = pick(doc().decks, r).name; D.setActive(n); return n; }),
    room: (r) => run(`room ${r}`, () => useStore.getState().setRoute(r)),
    newLayer: (region) => run(`newLayer ${region}`, () => A.createLayer({ select: { region }, cue: false })),
    chain: (layer, effect) => run(`chain ${layer}+${effect}`, () => A.addChainEffect(layer, effect)),
    unchain: (layer, entry) => run(`unchain ${layer}-${entry}`, () => A.removeChainEffect(layer, entry)),
    master: (name, v) => run(`master ${name}`, () => A.setMaster(name, v)),
    masterFx: (effect) => run(`masterFx ${effect}`, () => A.addMasterEffect(effect)),
    rmMasterFx: (id) => run(`rmMasterFx ${id}`, () => A.removeMasterEffect(id)),
    opacity: (layer, v) => A.setOpacity(layer, v),
    aim: (a) => run(`aim ${a}`, () => A.setAim(a)),
    layers: () => JSON.parse(useStore.getState().liveSceneJson || '{"layers":[]}').layers.map((l) => l.id),
  };
  log('installed ' + JSON.stringify(window.__gig.summary()));
})();
