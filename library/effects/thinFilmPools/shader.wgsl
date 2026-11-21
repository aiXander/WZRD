// thinFilmPools — a generator: an iridescent film across the wall, like oil on water or a
// soap film about to break. The film has a slowly flowing thickness; where it is thinnest
// it goes black (the black film of a soap bubble), and from each black pool's shore the
// light runs through the colour bands (a held ember red, orange, salmon, pink, lilac, a
// deep royal blue) up onto the thick ground. The pools drift, stretch into tongues, join
// and split; the film only shows where a soft sheen of light lies on it, and that sheen
// wanders, so parts of the wall dissolve into black and come back.
// Audio (`react`): every kick sends a wave of thickness out through the film from a
// wandering point: where it passes the film thins, so the pools swell, the bands are
// shoved outward and run hot (orange to gold), then fall back; bass thins the film (pools open) and lifts the
// light; mids push the creeping bands; highs stir the grain.
// Dials (float order): 0 size, 1 speed (integrated), 2 pools, 3 drain, 4 hue, 5 spectrum,
// 6 react, 7 grain, 8 frame, 9 gain, 10-12 the surface-map trio.
#import noise
#import color

// A flowing sine warp: folds the thickness field into tongues and bays.
fn turb(p0: vec2<f32>, t: f32) -> vec2<f32> {
    var p = p0; var f = 1.6;
    var r = mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
    for (var i = 0; i < 4; i = i + 1) {
        let phase = f * (r * p).y + t + f32(i);
        p += 0.5 * vec2<f32>(r[0][0], r[1][0]) * sin(phase) / f;
        r = r * mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
        f *= 1.5;
    }
    return p;
}
// Film grain, 24 fps, three sizes; scaled by the light it sits on (black stays 0).
fn film(col: vec3<f32>, uv: vec2<f32>, amt: f32) -> vec3<f32> {
    let fr = floor(state.time * 24.0) % 512.0;
    let px = uv * state.resolution.xy;
    let o = vec2<f32>(fr * 37.0, fr * 91.0);
    let n1 = hash22(floor(px) + o).x;
    let n2 = vnoise(px / 2.3 + o * 1.7);
    let n3 = vnoise(px / 5.5 + o * 0.9 + vec2<f32>(31.0, 7.0));
    let n = (0.38 * n1 + 0.4 * n2 + 0.22 * n3 - 0.5) * 1.6;
    let lum = max(col.r, max(col.g, col.b));
    return col * (1.0 + (0.04 + amt * 1.6 * (1.0 - 0.55 * lum)) * n);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let size = f_param(0u);
    let pools = f_param(2u);
    let drain = f_param(3u);
    let hue = f_param(4u);
    let spectrum = f_param(5u);
    let react = f_param(6u);
    let grain = f_param(7u);
    let gain = f_param(9u);
    let amount = f_param(12u);
    let t = i_param(1u);
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var bb = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    var ctr = vec2<f32>(0.5);
    var off = vec2<f32>(0.0);
    if (f_param(8u) < 0.5) {
        bb = region_bbox(); ctr = region_centroid();
        off = 20.0 * vec2<f32>(region_seed(), fract(region_seed() * 7.31));
    }
    // The frame's short side; a small region still gets a film of readable size (a
    // piece of a larger one), not a miniature of fine lines.
    let m = max(min((bb.z - bb.x) * aspect, bb.w - bb.y), 0.5);
    let pf = (uv - ctr) * vec2<f32>(aspect, 1.0) / m;               // frame units
    let sz = 0.7 * size;
    let p = pf / sz + off;

    // Audio, compressed (a low audio master still moves it; a loud one does not run away).
    let low = 1.2 * (1.0 - exp(-2.2 * state.audio_low * react));
    let on = 1.2 * (1.0 - exp(-2.2 * state.onset_low * react));

    // The thickness of the film.
    let q = turb(p * 1.5 + vec2<f32>(t * 0.012, 0.0), t * 0.14);
    let n = 0.75 * snoise(q * 0.55 + vec2<f32>(0.0, t * 0.016)) + 0.25 * snoise(q * 1.1 + vec2<f32>(7.0, -t * 0.021));
    let yy = clamp((uv.y - bb.y) / max(bb.w - bb.y, 1e-3), 0.0, 1.0);
    var h = mix(0.5 + 0.5 * n, yy + 0.35 * n, drain);
    // A kick: a wave of thinning leaves a wandering point and crosses the film (the pools
    // swell and the bands move outward where it passes). `1 - on`
    // is the time since the hit, so the crest rides out as the hit decays.
    let c0 = vec2<f32>(0.5 * sin(t * 0.05), 0.25 * sin(t * 0.07 + 1.0));
    let since = pow(clamp(1.0 - on, 0.0, 1.0), 0.7);
    let fr = (length(pf - c0) - 0.07 - 1.1 * since) / 0.2;
    let wave = exp(-fr * fr) * on * (0.15 + 0.85 * smoothstep(0.0, 0.35, since));
    h -= 0.13 * wave;
    let px = 1.0 / (state.resolution.y * m * sz);
    let g = length(vec2<f32>(dpdx(h), dpdy(h))) / px;
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    // b: the band coordinate, 0 at a pool's shore. Part height above the shore, part
    // distance from it, so bands are wide on flat ground without flooding it one colour;
    // wider on one side of the wall than the other, and that side wanders.
    let tide = 0.05 * sin(t * 0.045) + 0.025 * sin(t * 0.019 + 2.0);
    let thr = 0.2 + 0.36 * pools + tide + 0.035 * low;
    let s = snoise(pf * 0.35 + vec2<f32>(t * 0.012, -t * 0.01) + vec2<f32>(11.0, 3.0) + off);
    let wk = clamp(1.0 + 0.6 * snoise(pf * 0.25 + vec2<f32>(-t * 0.009, t * 0.007) + vec2<f32>(40.0, 7.0) + off), 0.4, 1.6);
    let b = (h - thr) / (0.3 * wk * sqrt(g * g + 0.9));
    let bp = max(b, 0.0);
    let rise = smoothstep(-0.06, 0.3, b);
    // The sheen: the film only shows where light lies on it.
    let lit = smoothstep(-0.75, 0.35, s + 0.3 * n);
    let e = rise * rise * (exp(-1.3 * bp) * 5.0 * pow(clamp(1.0 - bp / 2.0, 0.0, 1.0), 2.0) + 0.22)
          * lit * lit * (1.0 + 0.15 * low + 0.15 * wave);
    // The bands, as thermalHalo's: ember held at the shore, the warm body, fast through
    // pink and lilac, a deep blue on the high ground; they creep away from the pools.
    let span = 1.25 * spectrum + 1.4 * min(spectrum, 1.0);
    let hh = hue - 0.65 * (1.0 - smoothstep(0.1, 0.42, b)) - span * smoothstep(0.28, 1.1, b)
           - 0.9 * spectrum * smoothstep(1.2, 3.5, b) + 0.2 * sin(t * 0.04)
           - spectrum * 0.32 * sin(7.0 * min(bp, 1.6) - t * 0.2 + 2.0 * s - 0.8 * (1.0 - exp(-1.5 * state.audio_mid * react))) * smoothstep(0.15, 0.5, b) * (1.0 - smoothstep(1.0, 1.6, b))
           + 0.5 * wave;
    let t0 = oklch(0.68, 0.26, hh);
    let tint = t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
    let x = 2.2 * (1.0 - exp(-e * e / (e + 0.08) / 2.2));
    var col = vec3<f32>(1.0) - exp(-(tint + vec3<f32>(0.012)) * x);
    col = film(col, uv, grain * (1.0 + 0.6 * (1.0 - exp(-1.5 * state.audio_high * react))));
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(10u) + 0.5), uv, 0.004);
        if (u32(f_param(11u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
