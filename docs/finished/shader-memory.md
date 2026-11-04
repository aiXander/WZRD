# Shader inputs: surface maps, bakes, memory (finished 2026-11-04)

Effects condition on the surface they light and keep state between frames, in four phases,
all landed: **1** surface reads (`surface_*`, `conditioning`, `region_sdf`), **2** the `@wall`
gate + integrated dials (`i_param`), **3** memory (`fn update`, `sample_feedback`, Clear,
the verdict film), **4** parse-once (P0), sim steps + reduced-resolution memory (K13),
slots (`fn tick`, K12) and per-effect bakes (`fn prepare`, P1–P3). Decision ids (S*, W1,
D1, K*, P*) are still cited in code comments; their content lives in the reference.

Shared contracts as built: group-0 bindings 8 memory, 9 bake, 10 slots, 11–13 surface;
`memory_meta = (feedback age, slots age, flags 1 memory | 2 diagnose | 4 bake, scale code)`;
reserved names in `gpu.rs::prelude_names_are_reserved`.

Leftovers re-homed: open questions and engine follow-ups (film pacing, the two cost targets
missed by a hair, SDF slot eviction, the Linux conditioning watch, real-wall judgments) in
[backlog.md](../TODO/backlog.md) "Engine: shader memory…"; screen-bound checks in
[afk-test-session.md](../TODO/afk-test-session.md) B16; compute / particles in
[vj-toolbox.md](../TODO/vj-toolbox.md) Phase 2.

Done — see [reference/render-engine.md](../reference/render-engine.md) §2.4 ("Surface reads",
"Memory", "Slots", "Bakes"), [reference/effects-library.md](../reference/effects-library.md)
and skill `shader-craft`.
