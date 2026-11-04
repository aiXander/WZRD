// stoneCells — the wall cut into cells along its own edges, lit on the beat. Library
// generator. Audio: `kick`.
//
// The first effect with a bake (shader-memory P1, `fn prepare`). Cutting the wall into
// cells that follow its mortar, joints and carvings is heavy (each pixel weighs four
// candidate cells by the strongest wall edge between it and them), and it never
// changes, so `prepare` does it once per box and surface and `effect()` only reads the
// result: one tap per pixel. The rule the split follows: bake the field, decide in
// effect(). The cells are baked (which cell a pixel is in, how deep inside it, the
// wall's line there); which cells light, when, how bright and in what colour are live
// dials. That is also why the cell size is fixed: a dial in `prepare` is a load error.
//
// The bake: seeds on a jittered grid in canvas space (one cell layout across regions
// and layers). A pixel goes to the seed it reaches cheapest: the distance plus the
// wall's lines crossed on the way, as a path integral so the cells don't speckle
// (`CROSS` × the mean line strength along the segment × its length), so borders bend
// onto mortar, joints and frames. Then each cell is cut by the wall's colour patches
// (`regions_color`: a cornice, a pillar, a window bay): a cell never spans two, and a
// patch's outline is always a border. Lines are the show's outline + Canny maps where
// it has them, else the photo's own edge strength where its grain has a direction
// (`surface_flow`); with neither it is a plain Voronoi.
//
// Output of the bake: (cell id 0..1, inset: 0 on the cell's border → 1 a cell deep,
// the wall's line strength at the pixel, 1).
//
// Surface (f_param 8–10, the map trio; read in `effect()`, never in the bake, which
// must stay a pure function of the wall): Mask / Reveal light the cells by the picked
// map; Delay shifts each hit's timing by the map (read broad, about a cell wide), so
// a hit sweeps across the wall along it: from each region's rim to its heart on
// `regions_distance`, front to back on depth; Tint colours the cells from `tint` on
// the map's dark to `tint2` on its white.

const CELL: f32 = 0.07;     // cell spacing, canvas heights
const STEPS: i32 = 10;      // line samples between a pixel and a seed
const CROSS: f32 = 6.0;     // cost per unit of line along the way (× length)

fn hash2(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)), dot(p, vec2<f32>(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

fn hash1(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 311.7) * 43758.5453);
}

// The wall's lines at canvas uv, 0..1, a few pixels wide so a step along a segment
// can't jump over a thin one.
fn wall_line(uv: vec2<f32>) -> f32 {
    let px = 1.0 / max(state.resolution.y, 1.0);
    var e = 0.0;
    if (conditioning_bound(MAP_REGIONS_OUTLINE)) {
        e = smoothstep(0.1, 0.35, conditioning(MAP_REGIONS_OUTLINE, uv, 3.0 * px).r);
    }
    if (conditioning_bound(MAP_EDGES_CANNY)) {
        e = max(e, 0.6 * smoothstep(0.15, 0.45, conditioning(MAP_EDGES_CANNY, uv, 3.0 * px).r));
    } else {
        let flow = surface_flow(uv, 3.0 * px);
        e = max(e, smoothstep(0.25, 0.7, flow.w) * smoothstep(0.25, 0.6, flow.z));
    }
    return e;
}

// Which colour patch of the wall `uv` is in (0 everywhere without the map).
fn wall_patch(uv: vec2<f32>) -> vec3<f32> {
    if (!conditioning_bound(MAP_REGIONS_COLOR)) {
        return vec3<f32>(0.0);
    }
    return conditioning(MAP_REGIONS_COLOR, uv, 0.0).rgb;
}

// The mean line strength on the segment a → b (canvas uv).
fn line_along(a: vec2<f32>, b: vec2<f32>) -> f32 {
    var m = 0.0;
    for (var i = 0; i < STEPS; i++) {
        let t = (f32(i) + 0.5) / f32(STEPS);
        m += wall_line(mix(a, b, t));
    }
    return m / f32(STEPS);
}

fn seed_of(c: vec2<f32>) -> vec2<f32> {
    return c + 0.15 + 0.7 * hash2(c);
}

fn prepare(uv: vec2<f32>) -> vec4<f32> {
    // Canvas-height space, so cells are round whatever the canvas aspect.
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let to_uv = vec2<f32>(CELL / aspect, CELL);
    let p = uv / to_uv;
    let base = floor(p);
    // The three nearest seeds of the 3×3 around …
    var near = vec3<f32>(1e9);
    var near_c: array<vec2<f32>, 3>;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let c = base + vec2<f32>(f32(i), f32(j));
            let d = distance(p, seed_of(c)) * CELL;
            if (d < near.z) {
                if (d < near.y) {
                    near.z = near.y;
                    near_c[2] = near_c[1];
                    if (d < near.x) {
                        near.y = near.x;
                        near_c[1] = near_c[0];
                        near.x = d;
                        near_c[0] = c;
                    } else {
                        near.y = d;
                        near_c[1] = c;
                    }
                } else {
                    near.z = d;
                    near_c[2] = c;
                }
            }
        }
    }
    // … then with the lines crossed on the way: the cheapest two.
    var best = 1e9;
    var second = 1e9;
    var best_c = near_c[0];
    for (var k = 0; k < 3; k++) {
        let c = near_c[k];
        let cost = near[k] * (1.0 + CROSS * line_along(uv, seed_of(c) * to_uv));
        if (cost < best) {
            second = best;
            best = cost;
            best_c = c;
        } else if (cost < second) {
            second = cost;
        }
    }
    // The cell, cut by the colour patch the pixel is in; the patch's outline a border.
    let px = 1.0 / max(state.resolution.y, 1.0);
    let mine = wall_patch(uv);
    let id = hash1(dot(best_c, vec2<f32>(1.0, 157.0)) * 0.0137 + dot(mine, vec3<f32>(12.9, 78.2, 37.7)));
    var edge = 0.0;
    if (conditioning_bound(MAP_REGIONS_OUTLINE)) {
        edge = conditioning(MAP_REGIONS_OUTLINE, uv, 1.5 * px).r;
    }
    let inset = min(clamp((second - best) / CELL, 0.0, 1.0), 1.0 - clamp(edge * 2.0, 0.0, 1.0));
    return vec4<f32>(id, inset, wall_line(uv), 1.0);
}

// ── The surface-map trio: f_param 8 map (catalog index), 9 mode, 10 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_DELAY: u32 = 2u;
const M_TINT: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(8u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let density = clamp(f_param(0u), 0.0, 1.0);
    let rate = max(f_param(1u), 0.0);
    let fade = max(f_param(2u), 0.02);
    let outline = clamp(f_param(3u), 0.0, 1.0);
    let base = f_param(4u);
    let kick = f_param(5u);
    let spread = clamp(f_param(6u), 0.0, 1.0);
    let gain = f_param(7u);
    let tint = c_param(0u).rgb;
    let tint2 = c_param(1u).rgb;
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    let cell = sample_prepared(uv, 0.0);
    if (cell.a <= 0.0) {
        return vec4<f32>(0.0);
    }
    let id = cell.r;
    let inset = cell.g;
    // The map: one read in every mode, none at amount 0.
    let sm_mode = u32(f_param(9u) + 0.5);
    let sm_amt = clamp(f_param(10u), 0.0, 1.0);
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        sm_f = sm_field(uv, select(0.004, 0.035, sm_mode == M_DELAY || sm_mode == M_TINT));
    }

    // Hits on the beat grid. A lying-down audience: never more than 2.5 changes a
    // second, by halving the rate (so it stays on the grid), as strobeGate does.
    let bpm = max(state.bpm, 1.0);
    var r = rate;
    for (var n = 0; n < 8; n++) {
        if (r * bpm / 60.0 <= 2.5) {
            break;
        }
        r = r * 0.5;
    }
    let beats = state.time * bpm / 60.0;
    var t = beats * r;
    if (sm_amt > 0.0 && sm_mode == M_DELAY) {
        t -= sm_f * sm_amt;
    }
    let hit = floor(t);
    let ph = t - hit;
    // Which cells this hit lights, and the one before (still fading out of its tail).
    let lit = step(hash1(id * 97.13 + hit * 1.618), density);
    let env = exp(-ph / fade * 2.5);
    // A kick lights a cell set of its own for as long as the onset rings.
    let kicked = step(hash1(id * 13.7 + 0.37), density) * kick * state.onset_low;
    let level = max(lit * env, kicked) + base;

    // Filled (brighter toward the middle, dark on the border) or just the border.
    let fill = smoothstep(0.0, 0.18, inset) * (0.55 + 0.45 * inset);
    let border = 1.0 - smoothstep(0.02, 0.12, inset);
    let shape = mix(fill, border, outline);
    var col = mix(tint, tint2, step(1.0 - spread, fract(id * 7.31)));
    var i = clamp(level * shape * gain, 0.0, 1.0);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            i *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            i *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        } else if (sm_mode == M_TINT) {
            col = mix(col, mix(tint, tint2, smoothstep(0.1, 0.9, sm_f)), sm_amt);
        }
    }
    return vec4<f32>(col * i, i) * mask;
}
