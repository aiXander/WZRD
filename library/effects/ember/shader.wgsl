// ember — the clip as smouldering charcoal.
// Library footage effect. Audio: drive `heat`.
//
// Brightness becomes temperature on a fixed lump-and-crack charcoal texture
// (one 3×3 Voronoi pass in projector pixels: F2 − F1 is the crack). Mid-tones
// only glow in the cracks, which widen as it gets hotter; highlights glow
// through the whole lump. Each lump breathes on its own slow phase (no global
// flicker) and now and then a tiny hot speck flares. Colour is a fire ramp
// (deep red → orange → yellow-white), so every clip comes out the same material.
// `rate` is integrated: riding it slows the breathing, never jumps it.
// Surface (f_param 10–12, the map trio): Mask by the picked map; Heat lets the map
// set the temperature (hot on its white, cold on its black); Delay offsets each lump's
// breath by the field, so a slow wave of breathing rolls across its contours; Seams
// splits the charcoal along the map's lines, which smoulder wherever the clip is warm.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
// Neighbour reads clamp into the box, or its edge pulls in a dark seam.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);
const TAU: f32 = 6.2831853;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell + vec2<f32>(8192.0))))) * 2.3283064e-10;
}

fn luma(c: vec3<f32>) -> f32 { return sqrt(max(dot(c, LUMA), 0.0)); }

// Fire ramp in linear light: red first, green later, blue last.
fn fire(t0: f32) -> vec3<f32> {
    let t = clamp(t0, 0.0, 1.2);
    return vec3<f32>(t, pow(t, 3.0) * 0.62, pow(t, 7.0) * 0.25);
}

// ── The surface-map trio: f_param 10 map (catalog index), 11 mode, 12 amount ──
const M_MASK: u32 = 0u;
const M_HEAT: u32 = 1u;
const M_DELAY: u32 = 2u;
const M_SEAMS: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(10u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let size = max(f_param(0u), 3.0);
    let heat = f_param(1u);
    let blacks = clamp(f_param(2u), 0.0, 0.9);
    let cracks = clamp(f_param(3u), 0.0, 1.0);
    let crack_w = f_param(4u);
    let breathe = clamp(f_param(5u), 0.0, 1.0);
    let rate = f_param(6u);
    let specks = clamp(f_param(7u), 0.0, 1.0);
    let colour = clamp(f_param(8u), 0.0, 1.0);
    let gain = f_param(9u);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let px = uv * res;
    let t = state.time % 600.0;

    // Temperature: a 5-tap blur (one cell wide) before anything thresholds it.
    let d = vec2<f32>(size * 0.35) / res;
    let c0 = fx_in(uv).rgb;
    let blur = (c0 * 2.0 + tap(uv + vec2<f32>(d.x, d.y)).rgb + tap(uv - vec2<f32>(d.x, d.y)).rgb
              + tap(uv + vec2<f32>(d.x, -d.y)).rgb + tap(uv + vec2<f32>(-d.x, d.y)).rgb) / 6.0;
    let l = (luma(blur) - blacks) / max(1.0 - blacks, 1e-3);
    if (l <= 0.0) { return vec4<f32>(0.0); }
    // The map: one read (at the lump's centre for Delay), none at amount 0.
    let sm_mode = u32(f_param(11u) + 0.5);
    let sm_amt = clamp(f_param(12u), 0.0, 1.0);
    var sm_f = 0.0;
    if (sm_amt > 0.0 && sm_mode != M_DELAY) {
        sm_f = sm_field(uv, select(0.0, 0.004, sm_mode == M_HEAT));
    }
    // Highlights compress toward the top of the ramp rather than all reading white.
    var temp = 1.15 * (1.0 - exp(-1.6 * l * heat));
    if (sm_amt > 0.0 && sm_mode == M_HEAT) {
        temp = 1.15 * (1.0 - exp(-1.6 * l * heat * mix(1.0, 2.0 * sm_f, sm_amt)));
    }

    // Charcoal lumps: F1, F2 and the nearest seed's id.
    // A gentle fixed warp makes the lumps irregular instead of a honeycomb.
    let x0 = px / size;
    let x = x0 + 0.35 * sin(x0.yx * vec2<f32>(0.71, 0.53) + vec2<f32>(1.3, 4.1));
    let n = floor(x);
    let f = x - n;
    var f1 = 8.0;
    var f2 = 8.0;
    var id = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j = j + 1) { for (var i = -1; i <= 1; i = i + 1) {
        let g = vec2<f32>(f32(i), f32(j));
        let o = hash22(n + g);
        let r = g + o - f;
        let dd = dot(r, r);
        if (dd < f1) { f2 = f1; f1 = dd; id = n + g; } else if (dd < f2) { f2 = dd; }
    } }
    let edge = sqrt(f2) - sqrt(f1);          // 0 on a crack, ~0.5+ deep inside a lump
    let h = hash22(id + vec2<f32>(91.0, 17.0));

    // Breathing: each lump its own slow phase and depth.
    // ∫ rate dt (descriptor `integrate`): riding `rate` never jumps a lump's phase.
    var ph = i_param(6u) * (0.6 + 0.8 * h.x) + h.y;
    if (sm_amt > 0.0 && sm_mode == M_DELAY) {
        // The field at the lump's centre (not the pixel), so each lump breathes whole.
        ph += sm_field((id + vec2<f32>(0.5)) * size / res, size / res.y) * sm_amt * 1.5;
    }
    let b = 1.0 + breathe * (0.55 * sin(TAU * ph) - 0.15);
    let lt = temp * b;

    // Cracks open with heat; a lump's face lights only once it's hot (each its own point).
    let width = crack_w * (0.15 + lt) * 0.18 * (0.5 + h.y);
    var crack = 1.0 - smoothstep(width * 0.5, width * 1.5 + 0.02, edge);
    if (sm_amt > 0.0 && sm_mode == M_SEAMS) {
        crack = max(crack, sm_f * sm_amt);
    }
    let face_on = smoothstep(0.42 + 0.3 * h.x, 0.9 + 0.3 * h.x, lt);
    let face = face_on * (0.8 + 0.2 * smoothstep(0.0, 0.5, edge)) * (0.75 + 0.5 * h.y);
    var glow = max(crack * smoothstep(0.18, 0.6, lt) * cracks, face);
    // A lump's own face never goes fully dark where the clip is mid-bright: an ash glow.
    glow = max(glow, smoothstep(0.35, 0.9, lt) * 0.15 * (1.0 - cracks * 0.5));
    if (sm_amt > 0.0 && sm_mode == M_SEAMS) {
        // The wall's seams open earlier and burn brighter than the charcoal's own.
        glow = max(glow, sm_f * sm_amt * smoothstep(0.08, 0.4, lt) * 1.6);
    }

    // Hot specks: a few lumps flare a point now and then.
    let hs = hash22(id + vec2<f32>(5.0, 311.0));
    let cyc = fract(t * 0.23 * (0.5 + hs.x) + hs.y);
    let flare = select(0.0, exp(-cyc * 7.0) * (1.0 - smoothstep(0.004, 0.03, f1)), hs.x < 0.12 * specks);
    let speck = flare * smoothstep(0.25, 0.6, lt) * 2.0;

    // Colour: the crack is hotter than the face it splits.
    let tc = lt * mix(0.85, 1.15, crack) + speck * 0.5;
    var col = fire(tc) * glow * 1.3 + vec3<f32>(1.0, 0.62, 0.2) * speck;
    col = mix(vec3<f32>(dot(col, LUMA)) * normalize(c0 + vec3<f32>(1e-4)) * 1.7, col, colour);
    col = max(col, vec3<f32>(0.0));
    col = vec3<f32>(1.0) - exp(-col * 1.3);
    if (sm_amt > 0.0 && sm_mode == M_MASK) {
        col *= mix(1.0, sm_f, sm_amt);
    }
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
}
