// reactionDiffusion — Gray–Scott reaction–diffusion grown on the wall. Library
// generator; the first user of shader-memory Phase 4's steps + scale (K13).
//
// Memory: `"memory": {"steps": 4, "scale": 0.5}` in the descriptor, K7's whole budget
// (4 × ½² = one full-scale update): four simulation steps a frame on a half-resolution
// grid, so the pattern grows four times as fast as one step a frame would. Each texel
// holds (1 − A, B, |∇B|): the chemical A is ~1 almost everywhere, and f16 is precise
// near 0, not near 1, so storing its deficit keeps the slow feed term from rounding
// away; the gradient is the rim `effect()` draws, made here on the exact grid.
//
// `update`: one Gray–Scott step per call on the exact grid (`load_feedback`, a 3×3
// Laplacian, Karl Sims' weights, D_A = 1, D_B = 0.5; the grid's edge reflects, so no
// stripe forms along the box or canvas edge), at most one unit of
// simulation time per step, which is where the explicit scheme is stable. Feed and
// kill come from `pattern` (cells → coral → labyrinth) and from the wall:
// `surface_albedo` lets it feed on pale stone and raises the kill on dark slate,
// glass and sky, where the growth starves (`stone` = where that cut sits); the wall's
// part is baked once (`prepare`), the `stone` cut applied per step.
// Seeded at age 0 with a scatter of spots on the stone; a low-band kick drops more.
//
// `decay` (K15): the growth's own fade on top of the chemistry, retention per second
// = decay⁴. 1 (the default) = the pattern lives as long as it feeds; a little lower
// starves it slowly, 0 wipes it every frame. The shader assumes the descriptor's 4
// steps: each applies a quarter of the frame's decay.
//
// `effect`: one tap, read upsampled: B's body in `color`, its edges in `edge` × `rim`.
//
// Surface (f_param 7–9, the map trio; `stone` already feeds it on the wall's pale
// stone, the trio adds the operator's own map on top): Mask / Reveal light the growth
// by the picked map (in `effect`); Feed lets it grow only on the map's white (lines,
// regions' insides, pale patches), multiplying `stone`'s feeding; Pattern sets the
// kind of growth spot by spot: dividing cells on the map's dark, coral in between,
// labyrinths on its white. Feed and Pattern read the map in `update`: one read a
// step at half scale, about one full-canvas read a frame.

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

fn hash2(p: vec2<f32>) -> f32 {
    var v = vec2<u32>(vec2<i32>(p) + vec2<i32>(65536)) * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u;
    return f32(v.x) * 2.3283064e-10;
}

// The wall's part of `feeds`, baked once (shader-memory P1, `fn prepare`): the albedo's
// luma at a 0.004 blur and the coverage, which the 4 steps a frame read as one tap
// instead of five. Without the wall bundle (2, 1): fed everywhere at any `stone`.
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    if (state.surface_flags.z == 0u) {
        return vec4<f32>(2.0, 1.0, 0.0, 0.0);
    }
    return vec4<f32>(dot(surface_albedo(uv, 0.004), LUMA), surface_coverage(uv, 0.0), 0.0, 0.0);
}

// How well the growth feeds here: 1 on pale stone, 0 on dark slate, glass, sky and
// voids; 1 everywhere until the wall bundle has loaded (or without one).
fn feeds(uv: vec2<f32>) -> f32 {
    let lo = mix(0.05, 0.6, clamp(f_param(3u), 0.0, 1.0));
    let w = sample_prepared(uv, 0.0);
    return smoothstep(lo, lo + 0.3, w.x) * w.y;
}

// A spot of B where a jittered point of a 40-px cell falls within 5 px of `uv`, in
// a fraction `density` of the cells; `salt` picks another set of points.
fn spots(uv: vec2<f32>, density: f32, salt: f32) -> f32 {
    let p = uv * state.resolution.xy / 40.0;
    let cell = floor(p);
    let s = cell + vec2<f32>(salt * 17.0, salt * 31.0);
    if (hash2(s + vec2<f32>(3.0, 11.0)) > density) {
        return 0.0;
    }
    let at = cell + 0.25 + 0.5 * vec2<f32>(hash2(s), hash2(s + vec2<f32>(7.0, 5.0)));
    return 1.0 - smoothstep(3.0, 5.0, length((p - at) * 40.0));
}

// (feed, kill) along `pattern`: cells that divide (0), coral (0.5), labyrinth (1).
fn feed_kill(pattern: f32) -> vec2<f32> {
    let cells = vec2<f32>(0.0367, 0.0649);
    let coral = vec2<f32>(0.0545, 0.062);
    let maze = vec2<f32>(0.029, 0.057);
    let p = clamp(pattern, 0.0, 1.0);
    return select(mix(coral, maze, p * 2.0 - 1.0), mix(cells, coral, p * 2.0), p < 0.5);
}

// ── The surface-map trio: f_param 7 map (catalog index), 8 mode, 9 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_FEED: u32 = 2u;
const M_PATTERN: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(7u) + 0.5), uv, blur);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    var wet = feeds(uv);
    var pattern = f_param(0u);
    let sm_mode = u32(f_param(8u) + 0.5);
    let sm_amt = clamp(f_param(9u), 0.0, 1.0);
    if (sm_amt > 0.0 && (sm_mode == M_FEED || sm_mode == M_PATTERN)) {
        let f = sm_field(uv, 0.006);
        if (sm_mode == M_FEED) {
            wet *= mix(1.0, smoothstep(0.1, 0.6, f), sm_amt);
        } else {
            pattern = mix(pattern, f, sm_amt);
        }
    }
    if (feedback_age() == 0u) {
        let b = spots(uv, 0.55, 0.0) * step(0.5, wet);
        return vec4<f32>(0.5 * b, b, 0.0, 0.0);
    }
    // This texel and the grid's size, in memory texels (the box is whole texels).
    let texel = feedback_texel();
    let me = vec2<i32>(floor((uv - layer.layer_box.xy) / texel));
    let last = vec2<i32>(round((layer.layer_box.zw - layer.layer_box.xy) / texel)) - 1;
    let c = load_feedback(me).xy;
    var lap = -c;
    var grad = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) { continue; }
            let w = select(0.05, 0.2, i == 0 || j == 0);
            let n = load_feedback(clamp(me + vec2<i32>(i, j), vec2<i32>(0), last)).xy;
            lap += n * w;
            grad += vec2<f32>(f32(i), f32(j)) * n.y * w;
        }
    }
    let a = 1.0 - c.x;
    let b = c.y;
    var fk = feed_kill(pattern);
    // Starving off the stone: less feed, more kill, so B can't hold there.
    fk = vec2<f32>(fk.x * mix(0.6, 1.0, wet), fk.y + 0.03 * (1.0 - wet));
    let h = clamp(state.dt * 60.0 * f_param(1u), 0.0, 1.0);
    let r = a * b * b;
    // A's deficit u = 1 − A: du = −dA.
    let u = c.x + h * (lap.x + r - fk.x * c.x);
    var nb = b + h * (0.5 * lap.y + r - (fk.x + fk.y) * b);
    // decay (K15), a quarter of the frame's per step (4 steps).
    let d = clamp(f_param(2u), 0.0, 1.0);
    nb *= select(pow(d, state.dt), 0.0, d <= 0.0);
    // A kick drops fresh spots, a new set for each beat.
    let beat = floor(state.time * state.bpm / 60.0);
    let kick = clamp(state.onset_low * f_param(4u), 0.0, 1.0);
    nb = max(nb, kick * spots(uv, 0.08, beat + 1.0) * wet);
    return vec4<f32>(clamp(u, 0.0, 1.0), clamp(nb, 0.0, 1.0), length(grad), 0.0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    // The map (Mask, Reveal): one read, none at amount 0.
    let sm_mode = u32(f_param(8u) + 0.5);
    let sm_amt = clamp(f_param(9u), 0.0, 1.0);
    var sm_k = 1.0;
    if (sm_amt > 0.0 && sm_mode <= M_REVEAL) {
        let f = sm_field(uv, 0.003);
        sm_k = select(smoothstep(sm_amt - 0.1, sm_amt, f), mix(1.0, f, sm_amt), sm_mode == M_MASK);
    }
    let m = sample_feedback(uv);
    let body = smoothstep(0.12, 0.38, m.y);
    let rim = clamp(m.z * 12.0, 0.0, 1.0) * f_param(5u);
    let col = c_param(0u).rgb * c_param(0u).rgb * body * 0.85 + c_param(1u).rgb * c_param(1u).rgb * rim;
    let a = clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0);
    return vec4<f32>(col, a) * (mask * f_param(6u)) * sm_k;
}
