// dawnPortal — a mirror-symmetric light portal: a tunnel of nested diamonds zooming
// out of a white-hot core, an anamorphic horizon flare with bright knots, god rays
// fanning from the centre, a pale cool column of haze walled in by billowing cloud
// banks whose inner edges burn gold, chromatic halo arcs, drifting embers, film grain.
//
// Frame: Canvas (default) centres one portal on the canvas (cx/cy move it), so it can sit
// on a symmetric facade's axis; Region centres a portal per region. `size` zooms the whole
// composition (1 = the outer diamond reaches `size` frame heights from the centre).
//
// The wall: `rake` lights the relief from the portal (normals), `catch` makes the wall's
// own line drawing burn where the portal's light reaches it, like the cloud rims.
// Surface trio (f_param 20–22): Mask / Reveal / Warp (the whole portal bends along the
// map's slope) / Delay (the map offsets the tunnel's phase: diamonds bend around the
// wall's features) / Clouds (the map's bright masses become the cloud banks: they occlude
// the haze and their edges facing the portal catch gold rim light).
//
// Audio (scaled by `react`): a low kick sends a diamond pulse out through the tunnel and
// swells the flare; the high band makes the embers flicker.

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
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
}
const ROT = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);
fn fbm(p0: vec2<f32>, octaves: i32) -> f32 {
    var p = p0; var a = 0.5; var s = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        s += a * vnoise(p);
        p = ROT * p * 1.01 + vec2<f32>(3.1, 1.7);
        a *= 0.5;
    }
    return s;
}
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}
fn luma(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

// ── The surface-map trio: f_param 20 map (catalog index), 21 mode, 22 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;
const M_CLOUDS: u32 = 4u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(20u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let size = max(f_param(0u), 0.05);
    let rings = f_param(1u);
    let dw = max(f_param(2u), 0.1);
    let bw = f_param(3u);
    let haze = f_param(4u);
    let flare = f_param(5u);
    let rays_k = f_param(6u);
    let clouds = clamp(f_param(7u), 0.0, 1.0);
    let halo = f_param(8u);
    let grain = clamp(f_param(9u), 0.0, 1.0);
    let embers = f_param(10u);
    let T = i_param(11u);
    let quad = f_param(12u) >= 0.5;
    let canvas = f_param(13u) >= 0.5;
    let gain = f_param(16u);
    let rake = clamp(f_param(17u), 0.0, 1.0);
    let catch_k = clamp(f_param(18u), 0.0, 1.0);
    let react = clamp(f_param(19u), 0.0, 1.0);
    let sm_mode = u32(f_param(21u) + 0.5);
    let sm_amt = clamp(f_param(22u), 0.0, 1.0);

    let cool = c_param(0u).rgb * c_param(0u).rgb;
    let warm = c_param(1u).rgb * c_param(1u).rgb;
    let hot = vec3<f32>(1.0, 0.96, 0.88);

    // ── Frame: P in portal units (1 = the outer diamond's reach), y down.
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let b = region_bbox();
    var centre = region_centroid() + vec2<f32>(f_param(14u) * (b.z - b.x), f_param(15u) * (b.w - b.y));
    var fh = max(b.w - b.y, 0.05);
    if (canvas) {
        centre = vec2<f32>(0.5 + f_param(14u), 0.5 + f_param(15u));
        fh = 1.0;
    }
    let unit = fh * size;                                   // canvas heights per P unit
    var P = (uv - centre) * vec2<f32>(aspect, 1.0) / unit;
    let px = 1.0 / (max(state.resolution.y, 1.0) * unit);  // one pixel, in P units

    // ── Audio.
    let kick = clamp(state.onset_low, 0.0, 1.0) * react;
    let low = clamp(state.audio_low, 0.0, 1.0) * react;
    let high = clamp(state.audio_high, 0.0, 1.0) * react;

    // ── The map trio's reads: one (Mask, Reveal, Delay) or three (Warp, Clouds); none at 0.
    var f0 = 1.0;
    var g = vec2<f32>(0.0);
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP || sm_mode == M_CLOUDS) {
            let e = select(0.008, 0.02, sm_mode == M_WARP);
            f0 = sm_field(uv, e);
            let fx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e);
            let fy = sm_field(uv + vec2<f32>(0.0, e), e);
            g = vec2<f32>(fx - f0, fy - f0);
            if (sm_mode == M_WARP) { P -= g * (0.5 * sm_amt / unit); }
        } else {
            f0 = sm_field(uv, 0.004);
        }
    }

    let q = vec2<f32>(abs(P.x), select(P.y, abs(P.y), quad));  // the mirrored frame
    let ay = abs(P.y);
    let rp = length(P);

    // ── Cloud banks: a 2D billow field leaning outward, so the banks have lobes, overhangs
    // and holes; `inside` > 0 is cloud. The cool column of haze sits between them.
    let drift = vec2<f32>(T * 0.012, -T * 0.02);
    // The billow term reaches at most ~0.75 inward, so the column's middle skips the noise.
    var billow = 0.0;
    var inside = (q.x - bw) * 1.3 - 0.85 * clouds;
    if ((q.x - bw) * 1.3 > -0.8 * clouds - 0.05) {
        billow = fbm(q * vec2<f32>(1.5, 1.9) + drift + vec2<f32>(4.1, 9.3), 4);
        inside = (billow - 0.47) * 1.8 * clouds + (q.x - bw) * 1.3;
    }
    let illum = 0.35 + 0.65 * exp(-ay * 1.3);               // brighter toward the horizon

    var cloud_e = 0.0;
    var body_e = 0.0;
    // Bloom: the rims' light spilling a little way into the column.
    var bloom_e = clouds * illum * exp(min(inside, 0.0) / 0.05) * smoothstep(0.02, -0.01, inside) * 0.3;
    if (clouds > 0.0 && inside > -0.03) {
        let deep = max(inside, 0.0);
        let tex = vnoise(q * 13.0 + drift * 3.0 + vec2<f32>(2.0, 7.0));
        // The rim: a thin burning edge, brightest on the banks' inner faces.
        let rim = exp(-deep / 0.03) * smoothstep(-0.025, 0.0, inside)
                * (0.6 + 0.8 * tex) * exp(-max(q.x - bw, 0.0) * 1.4);
        // The lit interior: light soaking a little way in, mottled.
        let inner = exp(-deep / 0.18) * smoothstep(0.25, 0.85, billow * 0.7 + tex * 0.45);
        cloud_e = clouds * illum * rim * 1.9;
        body_e = clouds * illum * inner * 0.65;
    }

    // Clouds mode: the map's masses become the banks, rim-lit on the side facing the portal.
    var occl = 1.0;
    if (sm_amt > 0.0 && sm_mode == M_CLOUDS) {
        let mm = smoothstep(0.3, 0.7, f0);
        let outward = normalize(P + vec2<f32>(1e-4, 0.0));
        let gl = length(g);
        let facing = dot(g / max(gl, 1e-5), vec2<f32>(outward.x, outward.y));
        let strength = clamp(gl * 5.0, 0.0, 1.0);
        let lp = 0.3 + exp(-rp * 0.8);
        let m_rim = strength * smoothstep(-0.2, 0.7, facing) * lp * 1.8;
        cloud_e = mix(cloud_e, m_rim, sm_amt);
        body_e = mix(body_e, mm * lp * 0.03, sm_amt);
        occl = 1.0 - mm * sm_amt * 0.85;
    }

    // ── Haze: the cool column, warming toward its walls.
    let xin = clamp(q.x / max(bw, 1e-3), 0.0, 1.0);
    let band_e = haze * (1.0 - 0.6 * xin * xin) * smoothstep(0.03, -0.03, inside)
               * (0.4 + 0.6 * exp(-ay * 0.9)) * 0.42 * occl;
    let band_col = mix(cool, mix(cool, warm, 0.55), smoothstep(0.45, 1.0, xin));

    // ── Diamond tunnel: log-spaced nested rhombi zooming out of the core.
    let r1 = abs(P.x) / dw + abs(P.y);
    var s = log2(max(r1, 1e-4)) * rings - T * 0.3;
    if (sm_amt > 0.0 && sm_mode == M_DELAY) { s += f0 * sm_amt * 2.5; }
    let fs = fract(s);
    let dl = min(fs, 1.0 - fs);
    let ws = rings / (0.6931 * max(r1, 1e-3)) * length(vec2<f32>(1.0 / dw, 1.0)) * px;
    let line = (1.0 - smoothstep(0.0, 1.0, dl / max(ws * 1.3, 1e-4))) * (1.0 - smoothstep(0.12, 0.35, ws));
    let win = 1.0 - smoothstep(0.7, 1.05, r1);
    let facet_l = select(0.75, select(0.45, 1.0, P.y < 0.0), !quad);
    let facet = fs * fs * win * facet_l * 0.10 * (1.0 - smoothstep(0.12, 0.35, ws));
    let spoke = (1.0 - smoothstep(0.0, 1.0, abs(P.x) / (px * 1.4))) * win * exp(-r1 * 1.5) * 0.5;
    let pulse = exp(-abs(r1 - pow(fract(state.beat_phase), 0.7) * 1.05) * 35.0) * kick * 1.4 * win;
    let tun_e = (line * (0.3 + 1.1 * exp(-r1 * 2.2)) + spoke + pulse) * win * occl;

    // ── Core, horizon flare and god rays.
    let core = max(exp(-length(P * vec2<f32>(1.0, 1.8)) * 6.0) * 2.2 - 0.02, 0.0)
             + max(exp(-length(P * vec2<f32>(0.8, 4.5)) * 2.4) * 0.9 * (1.0 + 0.5 * low) - 0.02, 0.0);
    let knots = vnoise(vec2<f32>(q.x * 5.0 - T * 0.25, 3.7));
    let fl_amp = flare * (1.0 + 0.7 * low + 0.6 * kick);
    let streak = (exp(-ay / (2.2 * px + 0.004)) * exp(-q.x * 0.8) * (0.45 + 1.1 * knots * knots) * 1.7
               + exp(-ay * 14.0) * exp(-q.x * 1.6) * 0.3) * fl_amp;
    let ang = atan2(q.y, q.x);
    let rn = 0.65 * vnoise(vec2<f32>(ang * 9.0, T * 0.12)) + 0.35 * vnoise(vec2<f32>(ang * 23.0 + 5.0, T * 0.2));
    let rays = max(rn * rn * rn * exp(-rp * 1.5) * (0.35 + 0.65 * exp(-abs(ang) * 1.6)) - 0.012, 0.0)
             * rays_k * 2.2 * occl;

    // ── Halo arcs (chromatic) over the banks.
    var halo_c = vec3<f32>(0.0);
    if (halo > 0.0) {
        let R = 1.5;
        let k = 45.0;
        let hb = exp(-abs(rp - R) * k);
        halo_c = (warm * hb + vec3<f32>(0.5, 0.7, 1.0) * exp(-abs(rp - R * 0.985) * k) * 0.35
                 + vec3<f32>(1.0, 0.3, 0.1) * exp(-abs(rp - R * 1.015) * k) * 0.35)
               * halo * 0.45 * smoothstep(-0.1, 0.2, inside) * (0.25 + 0.75 * exp(-ay * 1.1));
    }

    // ── Embers drifting up through the banks (one per lit cell, mirrored).
    var ember_e = 0.0;
    if (embers > 0.0 && inside > -0.05) {
        let ep = q * 14.0 + vec2<f32>(0.0, T * 0.35);
        let c = floor(ep);
        let h = hash22(c + vec2<f32>(17.0, 3.0));
        let pos = c + vec2<f32>(0.25) + 0.5 * h;
        let d = length(ep - pos);
        let tw = 0.55 + 0.45 * sin(T * 2.3 + h.x * 40.0 + high * 3.0 * h.y);
        ember_e = exp(-d * d * 140.0) * step(0.9, hash22(c).y) * tw * embers * 2.0
                * smoothstep(-0.05, 0.1, inside) * illum;
    }

    // ── Assemble.
    let tun_col = mix(cool * 1.15, hot, exp(-r1 * 2.5));
    let rim_col = mix(warm, hot, min(cloud_e * cloud_e * 0.6, 0.8));
    let body_col = warm * vec3<f32>(1.0, 0.7, 0.5);
    let streak_col = mix(hot, mix(hot, warm, 0.6), smoothstep(0.2, 1.4, q.x));
    var col = band_e * band_col
            + tun_e * tun_col
            + facet * cool * occl
            + core * hot
            + streak * streak_col
            + rays * mix(hot, warm, 0.35)
            + cloud_e * rim_col
            + body_e * body_col
            + bloom_e * mix(warm, hot, 0.25) * occl
            + halo_c * mix(warm, hot, 0.4)
            + ember_e * warm * vec3<f32>(1.0, 0.8, 0.6);

    // ── The wall: its drawing burns where the portal's light reaches; relief lit from it.
    if (catch_k > 0.0) {
        let lineart = conditioning(MAP_LINEART_XDOG, uv, 0.0).r;
        let e = luma(col);
        col += catch_k * lineart * (0.1 * exp(-rp * 1.1) + 0.7 * min(e, 1.5)) * mix(warm, hot, 0.5);
    }
    if (rake > 0.0) {
        let n = surface_normal(uv, 0.004);
        let v = centre - uv;
        let l = normalize(vec3<f32>(v.x * aspect, -v.y, 0.25));
        col *= clamp(1.0 + rake * 8.0 * (dot(n, l) - l.z), 0.15, 3.0);
    }

    // ── Film grain (multiplicative: black stays black), at a film frame rate, 2 px grains.
    if (grain > 0.0) {
        let fr = floor(state.time * 24.0) % 512.0;
        let gh = hash22(floor(uv * state.resolution.xy * 0.5) + vec2<f32>(fr * 131.0, fr * 71.0)).x;
        col *= 1.0 + grain * (gh - 0.5) * 0.9;
    }

    col = vec3<f32>(1.0) - exp(-max(col, vec3<f32>(0.0)));
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, f0, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, f0);
        }
    }
    col = dither(col, uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
