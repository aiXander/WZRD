// fireflies — light sources shed embers, fireflies and a living halo.
// Library footage effect. Audio: drive `sparks` (or `flicker`).
//
// Made for clips whose subject gives off light (a torch, a glowing creature):
// the clip plays as is, and its light gets three things the AI render lacks.
//   - Particles born where the clip is bright, three parallax layers of them.
//     Rise: embers drift up out of every light and fade by height. Hover:
//     fireflies wander and blink round the lit areas. Swarm: both at once.
//     Stateless: a particle reads the clip at its own birth point (rise) or
//     where it hovers, so the plume follows the light with no history.
//   - A halo round anything over `threshold`, from 8 taps on a spiral, with a
//     floor subtracted so it never lights the region as a rectangle.
//   - Torch flicker: the clip's dimmer light (what the source casts on stone)
//     breathes on a slow multi-sine, the bright core barely, so the wall seems
//     lit by a flame. Smooth, ≤ ±35 %, never a hard flash.
// `rise` is integrated: riding it speeds the plume up, never jumps the lattice.
// Surface (f_param 12–14, the map trio): Mask by the picked map; Spawn lets the map's
// white shed particles of its own (embers rise off the wall's lines, fireflies gather
// on them, in the ember / firefly colour), no clip light needed; Density thins the
// particles on the map's black and fills them in on its white.

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn hash3(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(vec3<i32>(p) + vec3<i32>(65536)))) * 2.3283064e-10;
}

// Perceptual brightness of a premultiplied tap.
fn bright(c: vec4<f32>) -> f32 {
    return sqrt(max(dot(c.rgb, LUMA), 0.0));
}

// One particle layer. `p` is in pixels, `s` the cell size, `k` the layer.
// Returns premultiplied light.
// ── The surface-map trio: f_param 12 map (catalog index), 13 mode, 14 amount ──
const M_MASK: u32 = 0u;
const M_SPAWN: u32 = 1u;
const M_DENSITY: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(12u) + 0.5), uv, blur);
}

fn particles(p: vec2<f32>, s: f32, k: f32, mode: u32, rise: f32, life: f32,
             thr: f32, size: f32, tint: vec3<f32>, res: vec2<f32>, sm_mode: u32, sm_amt: f32) -> vec3<f32> {
    let t = state.time % 3600.0;
    let rising = mode != 1u;
    // Rise: the whole lattice drifts up (y-down pixels), each column at its own speed.
    // ∫ rise dt (descriptor `integrate`) for the drift: riding `rise` never jumps it.
    let col_h = hash3(vec3<f32>(floor(p.x / s), k * 31.0, 7.0));
    let v = select(0.0, rise * (0.6 + 0.8 * col_h.x) * (0.7 + 0.3 * k), rising);
    let vt = select(0.0, i_param(4u) * (0.6 + 0.8 * col_h.x) * (0.7 + 0.3 * k), rising);
    let q = vec2<f32>(p.x, p.y + vt);
    let cell = floor(q / s);
    let h = hash3(vec3<f32>(cell, k * 17.0 + 3.0));
    let h2 = hash3(vec3<f32>(cell, k * 17.0 + 9.0));
    // Sparse: only some cells hold a particle (Density: up to nearly all, decided below).
    let density = sm_amt > 0.0 && sm_mode == M_DENSITY;
    if (h2.z > select(0.7, 0.98, density)) { return vec3<f32>(0.0); }
    let ph = h.z * 6.2831853;
    // Wander within the cell (amplitude keeps the particle inside it).
    let wob = vec2<f32>(sin(t * (0.7 + h2.x) + ph), cos(t * (0.9 + h2.y) + ph * 1.3)) * 0.12;
    let centre_q = (cell + vec2<f32>(0.5) + (h.xy - 0.5) * 0.26 + wob) * s;
    let centre_p = vec2<f32>(centre_q.x, centre_q.y - vt);
    let d = length(p - centre_p);
    // Kept under an eighth of the cell, so a disc never crosses into the next one.
    let r = min(size * (0.6 + 0.8 * h2.x) * (0.8 + 0.25 * k), 0.12 * s);
    if (d > r * 2.0) { return vec3<f32>(0.0); }

    var energy = 0.0;
    var heat = 1.0;
    var src = vec4<f32>(0.0);
    var at = centre_p;       // where it reads its light: its birth point, or where it hovers
    var life_k = 1.0;        // its envelope (age or blink), apart from the light
    if (rising) {
        // Each particle cycles through a life; it is born at a fixed point and
        // reads the light there (so a plume rises from wherever the light is now).
        let period = life * (0.7 + 0.6 * h.x);
        let cyc = (t + h.y * period) / period;
        let age = fract(cyc);
        let birth = centre_p + vec2<f32>(0.0, v * age * period);
        at = birth;
        src = tap(birth / res);
        let b = bright(src);
        life_k = pow(1.0 - age, 1.3) * smoothstep(0.0, 0.05, age);
        energy = smoothstep(thr, thr + 0.25, b) * life_k;
        heat = 1.0 - age;
    } else {
        // Hover: a slow blink, each fly its own phase and rate.
        src = tap(centre_p / res);
        let b = bright(src);
        let blink = pow(max(sin(t * (0.8 + 1.2 * h.x) + ph), 0.0), 3.0);
        life_k = blink;
        energy = smoothstep(thr * 0.5, thr * 0.5 + 0.3, b) * blink;
    }
    // The map, read once per particle where it reads its light (≤ 3 reads a pixel).
    var wall = 0.0;
    if (sm_amt > 0.0 && sm_mode != M_MASK) {
        let fb = sm_field(at / res, 0.003);
        if (sm_mode == M_DENSITY) {
            if (h2.z > 0.7 * mix(1.0, 1.4 * fb, sm_amt)) { return vec3<f32>(0.0); }
        } else {
            wall = smoothstep(0.15, 0.6, fb) * sm_amt * life_k;
            energy = max(energy, wall);
        }
    }
    if (energy <= 0.0) { return vec3<f32>(0.0); }
    // Per-particle twinkle, own phase: never in step across the wall.
    energy *= 0.75 + 0.25 * sin(t * (9.0 + 7.0 * h2.y) + ph * 3.0);
    // Soft disc with a hot pin-point core.
    let x = d / r;
    let shape = exp(-x * x * 2.2) + 1.5 * exp(-x * x * 14.0);
    // Colour: the light it was born from, pulled toward the tint; embers cool
    // from white-gold to red as they age.
    var hue = mix(sqrt(max(src.rgb / max(src.a, 1e-4), vec3<f32>(0.0))), sqrt(tint), 0.6);
    if (sm_amt > 0.0) {
        // Spawned off the wall: no clip light to borrow, so the tint itself.
        hue = mix(hue, sqrt(tint), clamp(wall / max(energy, 1e-4), 0.0, 1.0));
    }
    var col = hue * hue;
    if (rising) {
        let cool = vec3<f32>(1.0, 0.35 + 0.65 * heat, 0.15 + 0.85 * heat * heat);
        col = col * cool + vec3<f32>(0.5) * heat * heat * heat;
    }
    return col * shape * energy;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let mode = u32(clamp(f_param(0u), 0.0, 2.0) + 0.5);
    let sparks = f_param(1u);
    let size = max(f_param(2u), 0.5);
    let cell = max(f_param(3u), 6.0);
    let rise = f_param(4u);
    let life = max(f_param(5u), 0.2);
    let threshold = f_param(6u);
    let halo = f_param(7u);
    let radius = f_param(8u);
    let flicker = clamp(f_param(9u), 0.0, 1.0);
    let base = f_param(10u);
    let gain = f_param(11u);
    let tint = c_param(0u).rgb * c_param(0u).rgb;
    let fly = c_param(1u).rgb * c_param(1u).rgb;

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    let c = fx_in(uv);
    let b = bright(c);
    let sm_mode = u32(f_param(13u) + 0.5);
    let sm_amt = clamp(f_param(14u), 0.0, 1.0);

    // Torch flicker: three incommensurate sines plus a per-region phase, the
    // dim cast light moves most, the source itself least.
    let t = state.time % 3600.0;
    let ph = region_seed() * 37.0;
    let wav = sin(t * 7.3 + ph) * 0.5 + sin(t * 13.1 + ph * 1.7) * 0.3 + sin(t * 2.9 + ph * 0.6) * 0.6;
    let fl = 1.0 + flicker * 0.25 * wav * (1.0 - 0.7 * smoothstep(0.5, 0.9, b));
    var col = c.rgb * base * fl;

    // Halo: 8 taps on a golden-angle spiral; only light over the threshold spills.
    if (halo > 0.0) {
        let r = radius / res;
        // A random rotation per pixel: 8 fixed taps ghost the source as 8
        // copies; jittered, they read as a fine static grain instead (a
        // structured jitter like IGN shows as a visible crosshatch).
        let ign = hash3(vec3<f32>(floor(p), 5.0)).x;
        var spill = vec3<f32>(0.0);
        for (var i = 0; i < 8; i = i + 1) {
            let k = f32(i) + 0.5;
            let a = k * 2.3999632 + ign * 6.2831853;
            let s = tap(uv + vec2<f32>(cos(a), sin(a)) * r * sqrt((k + ign - 0.5) / 8.0));
            let w = max(bright(s) - threshold, 0.0);
            spill += s.rgb / max(dot(s.rgb, LUMA), 1e-4) * w * w;
        }
        // Floor so the tail ends instead of washing the region.
        let g = max(spill / 8.0 - vec3<f32>(0.004), vec3<f32>(0.0));
        col += g * tint * halo * 3.0 * (1.0 + flicker * 0.35 * wav);
    }

    if (sparks > 0.0) {
        let ember = select(tint, fly, mode == 1u);
        var sp = vec3<f32>(0.0);
        if (mode == 2u) {
            // Swarm: embers in the two near layers, fireflies in the far one.
            sp += particles(p, cell, 0.0, 0u, rise, life, threshold, size, tint, res, sm_mode, sm_amt);
            sp += particles(p, cell * 1.7, 1.0, 0u, rise, life, threshold, size, tint, res, sm_mode, sm_amt);
            sp += particles(p, cell * 2.9, 2.0, 1u, rise, life, threshold, size, fly, res, sm_mode, sm_amt);
        } else {
            sp += particles(p, cell, 0.0, mode, rise, life, threshold, size, ember, res, sm_mode, sm_amt);
            sp += particles(p, cell * 1.7, 1.0, mode, rise, life, threshold, size, ember, res, sm_mode, sm_amt);
            sp += particles(p, cell * 2.9, 2.0, mode, rise, life, threshold, size, ember, res, sm_mode, sm_amt);
        }
        col += sp * sparks;
    }

    // Roll off rather than clip, so hot sparks over a hot core stay readable.
    col = max(col, vec3<f32>(0.0));
    col = col / (1.0 + 0.25 * max(col - vec3<f32>(1.0), vec3<f32>(0.0)));
    let a = clamp(max(c.a * base, max(col.r, max(col.g, col.b))), 0.0, 1.0);
    var out = vec4<f32>(col, a) * (mask * gain);
    if (sm_amt > 0.0 && sm_mode == M_MASK) {
        out *= mix(1.0, sm_field(uv, 0.002), sm_amt);
    }
    return out;
}
