// jewelVortex — a generator: a jewelled whirlpool, spiral arms of an analytic polar
// power-law vortex studded with glinting beads that travel along them, thin crests of
// light on black, winding slowly between a tight coil and loose open arms.
// Adapted from "chunderfpv jvr2" ("Jeweled Vortex", ISF) by chunderfpv (no licence
// stated; itself a remix of a Shadertoy log-spiral piece). Ported and reworked for WZRD.
//
// The vortex: r = s·ρ^(1/e) (ρ = radius), v = angle in turns; arms are bands of
// rv = r − v, `cr = ceil(rv)` the arm index, beads the phase sc = t + π(cr + v)²/n
// along each arm. Computed in log space (the original scaled uv by up to 1e18), the
// morph mapped to |t| ∈ [0.14, 0.92] (the original went singular at t = 0 and |t| → 1),
// the arms and beads fade where they would alias, black between them. Added: `arms`
// spiral starts (v = arms·angle/2π stays seamless for whole numbers), rings 0.4× as
// dense as the original so the arms read as a whirlpool, not concentric rings.
// Surface hooks: relief (surface_depth bends the radius: the vortex wraps the relief and
// pours into the deepest point), glint (surface_normal: beads flash where the wall's
// facets face a light orbiting with the spin). Trio: f_param 21–23.
// Audio (`react`): kick → a ring of bright beads runs outward; mid → twist; high onsets
// sparkle beads and glints.

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
const BEADS: f32 = 1.3;          // bead density along the arms (the ring density is 0.4× the original)

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// The seven palettes, each periodic in t (period 1), as linear RGB. `hot` 0..1 pushes a
// crest toward white (lighter, less chroma); `sat` scales chroma.
fn jv_palette(t: f32, mode: u32, hot: f32, sat: f32) -> vec3<f32> {
    let s = TAU * t;
    var l = 0.7; var c = 0.16; var h = 0.0;
    if (mode == 0u) {          // Jewel: ruby, topaz, emerald, sapphire, amethyst
        h = 0.45 + s; l = 0.68; c = 0.17;
    } else if (mode == 1u) {   // Ember: deep red to amber
        h = 0.78 + 0.42 * sin(s); l = 0.64 + 0.1 * sin(s + 1.2); c = 0.17;
    } else if (mode == 2u) {   // Ice: cyan to cold blue
        h = 3.95 + 0.45 * sin(s); l = 0.8; c = 0.11;
    } else if (mode == 3u) {   // Acid: lime against hot magenta
        h = mix(2.1, 5.95, smoothstep(-0.35, 0.35, sin(s))); l = 0.78; c = 0.21;
    } else if (mode == 4u) {   // Aurora: green, teal, violet
        h = 3.7 + 1.3 * sin(s); l = 0.74; c = 0.15;
    } else if (mode == 5u) {   // Gold: warm gold to pale champagne
        h = 1.32 + 0.14 * sin(s); l = 0.8 + 0.07 * sin(s + 0.7); c = 0.12;
    } else {                   // Mono: the picked colour, its lightness breathing along the arms
        let cc = c_param(0u).rgb;
        let pick = cc * cc;
        let grey = vec3<f32>(dot(pick, vec3<f32>(0.2126, 0.7152, 0.0722)));
        let base = max(mix(grey, pick, sat), vec3<f32>(0.0)) * (0.75 + 0.25 * cos(s));
        return mix(base, vec3<f32>(max(base.r, max(base.g, base.b))) * 1.2, hot * 0.6);
    }
    return oklch(min(l + 0.22 * hot, 0.97), c * sat * (1.0 - 0.75 * hot), h);
}

// 0..1..0 ping-pong, period 2 (x on [0, 1] passes through).
fn pingpong(x: f32) -> f32 {
    return 1.0 - abs(1.0 - 2.0 * fract(x * 0.5));
}

// ── The surface-map trio: f_param 21 map, 22 mode, 23 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(21u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let zoom = max(f_param(4u), 0.05);
    let twist_dial = f_param(5u);
    let power = f_param(7u);
    let arms = floor(clamp(f_param(6u), 1.0, 8.0) + 0.5);
    let inward = f_param(8u) > 0.5;
    let focus = clamp(f_param(9u), 0.0, 1.0);
    let bead_size = clamp(f_param(10u), 0.0, 1.0);
    let pal = u32(clamp(f_param(11u), 0.0, 6.0) + 0.5);
    let sat = f_param(13u);
    let gain = f_param(14u);
    let canvas = f_param(17u) > 0.5;
    let relief = f_param(18u);
    let glint = f_param(19u);
    let react = f_param(20u);
    let sm_mode = u32(f_param(22u) + 0.5);
    let sm_amt = clamp(f_param(23u), 0.0, 1.0);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);

    // Frame: the region's centroid and box (size from its height, or 0.6 × its width
    // for a long flat region), or the whole canvas. Sizes in canvas heights.
    var centre = vec2<f32>(0.5);
    var size = 1.0;
    var box = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    var seed = 0.0;
    if (!canvas) {
        box = region_bbox();
        let bh = abs(box.w - box.y);
        let bw = abs(box.z - box.x) * aspect;
        size = max(max(bh, 0.6 * bw), 1e-3);
        centre = region_centroid();
        seed = region_seed();
    }
    centre += vec2<f32>(f_param(15u) * size / aspect, -f_param(16u) * size);
    var d = (uv - centre) * vec2<f32>(aspect, 1.0) / size;   // ±0.5 ≈ the frame's half-height

    // Vignette to black toward the box's edge (an ellipse in box space).
    let bc = 0.5 * (box.xy + box.zw);
    let bhalf = max(0.5 * abs(box.zw - box.xy), vec2<f32>(1e-4));
    let bl = length((uv - bc) / bhalf);
    let edge = 1.0 - smoothstep(0.6, 1.0, bl);
    if (edge <= 0.0) { return vec4<f32>(0.0); }

    // Trio Warp: push the domain along the map's slope (three reads at a blur).
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let e = 0.02;
            let f0 = sm_field(uv, e);
            let fx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e);
            let fy = sm_field(uv + vec2<f32>(0.0, e), e);
            d -= vec2<f32>(fx - f0, fy - f0) * (0.6 * sm_amt / size);
        } else {
            sm_f = sm_field(uv, 0.006);
        }
    }

    // ISF space: y up, then the original's u = −u.yx.
    let u = vec2<f32>(d.y, -d.x) / zoom + vec2<f32>(1e-7, 0.0);
    let ulen = max(length(u), 1e-6);
    var lrho = log(ulen * 3.0);
    var bend_a = 0.0;

    // Relief sink: nearer relief (depth → 1) pushes outward, the deepest point becomes the
    // drain; and the arms swirl a little round it. No depth map: flat.
    if (relief > 0.0 && depth_bound()) {
        let dep = surface_depth(uv, 0.03);
        let rel = select(0.0, dep - 0.5, dep > 0.002);
        lrho += relief * 1.8 * rel;
        bend_a = relief * 1.4 * rel;
    }

    // Morph: manual position plus an integrated ping-pong drift, mapped away from the
    // original's singularities (|t| = 0 and |t| → 1).
    let mlin = pingpong(f_param(2u) + i_param(3u) + seed * 0.18);
    let m = smoothstep(0.0, 1.0, mlin);
    let at = mix(0.14, 0.92, m);
    let n = -log(1.0 - at);                       // 0.15 … 2.5
    let e = n * max(power - at, 0.2);
    let sgn = select(1.0, -1.0, inward);
    let ns = sgn * n;
    let es = sgn * e;
    let s = (5.0 + 25.0 * at) * 0.4;
    let ro = log(n) * s * PI * 0.5 * pow(at, 0.2);  // morph-coupled wind-up

    let twist = twist_dial + react * state.audio_mid * 0.6;
    let lr = clamp(lrho / es, -12.0, 7.0);         // log of the original's `fr`
    let fr = exp(lr);
    let r = s * fr;
    let a = atan2(u.y, u.x) + ro + i_param(1u) + seed * TAU + twist * lrho + bend_a;
    let v = arms * a / TAU;                       // `arms` spiral starts (integer: seamless)
    let rv = r - v;
    let cr = ceil(rv);
    let pos = cr + v;                             // runs continuously along an arm
    let vd = cos(TAU * pos / ns);
    var sc = i_param(0u) + seed * 17.0 + BEADS * PI * pos * pos / ns;
    if (sm_amt > 0.0 && sm_mode == M_DELAY) {
        sc += sm_f * sm_amt * TAU * 1.5;
    }

    // Anti-aliasing, analytic (no derivatives): rv and sc cycles per projector pixel.
    let pu = 1.0 / (max(state.resolution.y, 1.0) * size * zoom);
    let rad = (r / es - arms * twist / TAU) / ulen; // ∂rv/∂|u|
    let tan_ = arms / (TAU * ulen);               // ∂v per unit arc
    let g_rv = sqrt(rad * rad + tan_ * tan_) * pu;
    let g_sc = abs(BEADS * TAU * pos / ns) * sqrt(tan_ * tan_ + (twist * tan_) * (twist * tan_)) * pu * 3.0 / TAU;
    let aa_arm = 1.0 - smoothstep(0.18, 0.45, g_rv);
    let aa_bead = 1.0 - smoothstep(0.12, 0.35, g_sc);
    if (aa_arm <= 0.0) { return vec4<f32>(0.0); }

    // Arm cross-section: the original's |sin(π rv)|^(|e|+2), sharpened by focus, but never
    // thinner than ~1.3 px.
    let k_want = (abs(e) + 2.0) * (1.0 + 7.0 * focus);
    let k_px = 0.14 / max(g_rv * g_rv * 1.7, 1e-6);
    let arm_k = clamp(min(k_want, k_px), 1.0, 60.0);
    let armline = pow(max(abs(sin(PI * rv)), 1e-6), arm_k);

    // Glint: beads flash (swell, whiten) where the wall's facets face a light orbiting
    // with the spin.
    var gl = 0.0;
    if (glint > 0.0 && conditioning_bound(MAP_DEPTH_NORMALS)) {
        let nrm = surface_normal(uv, 0.01);
        let la = i_param(1u) + 0.9 + seed * TAU;
        // How far the facet turns toward the light (sin of its tilt × alignment): 0 on a
        // flat wall, ~0.2 on a moulding facing it. Flat stays untouched.
        let facing = dot(nrm.xy, vec2<f32>(cos(la), sin(la)));
        gl = glint * smoothstep(0.02, 0.12, facing) * (1.0 + state.onset_high * react);
    }

    // Kick: a ring of bright, swollen beads leaves the centre.
    let rn = length(d) * 2.0;
    let front = rn - state.beat_phase * 1.2;
    let ring = exp(-front * front * 30.0) * state.onset_low * react;

    // Beads: sin(sc)·cos(2sc) peaks at 1 (the jewel) with two small satellites.
    let bwave = sin(sc) * cos(2.0 * sc);
    var bead = pow(max(bwave, 1e-6), mix(5.0, 0.8, bead_size) / (1.0 + 1.5 * min(ring, 1.0) + 1.5 * gl));
    bead = mix(0.12, bead, aa_bead);
    // High onsets sparkle a few beads (a bead's identity: its arm and its crest number).
    let bead_id = floor((sc + 0.5 * PI) / TAU);
    let spark = step(0.86, hash22(vec2<f32>(cr, bead_id)).x) * state.onset_high * react;
    let bead_gain = 1.0 + 1.5 * ring + 1.6 * spark + 2.0 * gl;

    // Light: dim threads along the arms (fewer as focus rises), bright beads on them,
    // the original's per-arm swell (0.2 + |vd|), the ring vignette min(fr^0.3, 1/fr).
    let vig = exp(min(0.3 * lr, -lr));
    let thread = (1.0 - focus) * 0.35 + 0.04;
    var energy = armline * (thread + 0.3 * ring + 0.4 * gl + bead * bead_gain * 1.5) * (0.25 + abs(vd)) * vig * aa_arm * edge;
    energy = max(energy - 0.012, 0.0) * gain;

    let hot = clamp(energy * 0.8 * (1.0 + gl), 0.0, 1.0);
    let tcol = i_param(12u) + 0.1 * r + 0.12 * vd + seed;
    var col = jv_palette(tcol, pal, hot, sat) * energy * 1.8;
    col = vec3<f32>(1.0) - exp(-col);

    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
