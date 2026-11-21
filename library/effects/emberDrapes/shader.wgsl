// emberDrapes — a generator: a few tall pleats of light on pure black, like the folds of a
// backlit curtain (a sibling of thermalHalo: its colour schedule, energy curve and grain).
// How it is drawn: a sheet has a coordinate s along its width, and the point s hangs at
// screen x = s + A1 cos(s + p1). Where A1 > 1 the sheet doubles back once per period: that
// doubled stretch is a pleat, with a fold edge on each side. Every sheet point carries a
// band value (0 = ember core .. 1.8 = black) that is 0 near the middle of the doubled
// stretch, about 1 (blue) at its fold edges and runs on to black just outside them, so
// each pleat carries the whole run of colour across its own width and the sheet between
// pleats is exactly black. For each pixel the loop walks the stretch of sheet that can
// reach it and adds up what lands there: each step is a straight piece of sheet splatted
// through a soft kernel, so a fold is a crisp but unaliased edge.
// A1 and p1 change with height and time: pleats lean, swell, pinch shut, slide.
// Audio (`react`, compressed): bass widens the pleats and lifts the light; a kick sends a
// kink up the pleats from the bottom (`1 - on` is the time since the hit), bending each
// sideways and brightening it as it passes; mids sway them; highs stir the grain.
// Dials (float order): 0 folds, 1 speed (integrated), 2 pleat, 3 hue, 4 spectrum, 5 react,
// 6 grain, 7 frame, 8 gain, 9-11 the surface-map trio.
#import noise
#import color

// Film grain, 24 fps (thermalHalo's): single pixels plus soft clumps, scaled by the light
// it sits on, so black stays exactly 0.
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
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let pleat = f_param(2u);
    let hue = f_param(3u);
    let spectrum = f_param(4u);
    let react = f_param(5u);
    let grain = f_param(6u);
    let gain = f_param(8u);
    let amount = f_param(11u);
    let kx = f_param(0u) * 3.0;                         // sheet radians per frame short half-side
    var t = i_param(1u) * 2.2;
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var bb = region_bbox();
    var seed = region_seed();
    if (f_param(7u) > 0.5) { bb = vec4<f32>(0.0, 0.0, 1.0, 1.0); seed = 0.0; }
    t += 40.0 * seed;
    let hw = 0.5 * (bb.z - bb.x) * aspect;
    let hh = 0.5 * (bb.w - bb.y);
    let m = max(min(hw, hh), 1e-3);                     // the frame's short half-side
    let X0 = (uv.x - 0.5 * (bb.x + bb.z)) * aspect / m * kx + 6.283 * seed;
    let Y = (bb.w - uv.y) / m;                          // up from the bottom
    let yn = Y / (2.0 * hh / m);                        // 0 bottom .. 1 top
    // a slow monotone warp of the screen: pleats of unequal width and spacing
    let X = X0 + 0.9 * sin(0.37 * X0 + 0.3 * Y + t * 0.06) + 0.5 * sin(0.83 * X0 - t * 0.045 + 2.0);

    // Audio, compressed: a quiet signal still moves the piece, a loud one does not run away.
    let low = 1.2 * (1.0 - exp(-2.2 * state.audio_low * react));
    let on = 1.2 * (1.0 - exp(-2.2 * state.onset_low * react));
    let since = pow(clamp(1.0 - on, 0.0, 1.0), 0.7);
    let kf = (yn + 0.1 - 1.25 * since) / 0.13;
    let bump = exp(-kf * kf) * on;                      // the kick's kink, climbing as the hit decays

    let osc = 0.5 + 0.5 * sin(1.3 * Y - t * 0.19 + 0.45 * X0 + 1.2 * sin(0.5 * Y + t * 0.07));
    let A1 = 1.0 + (1.5 + 2.4 * pleat) * osc + 0.35 * low;
    let p1 = 0.5 * Y + t * 0.05 + 1.1 * sin(t * 0.11) + 0.6 * sin(t * 0.047 + 2.0) + 0.9 * sin(0.8 * Y - t * 0.11)
           + 0.5 * state.audio_mid * react + 0.9 * bump;
    let dl = 0.4 * sin(t * 0.08 + 0.3 * X0);            // the core sits off the pleat's centre, and wanders
    let cd = cos(dl); let sd = sin(dl);
    let inv = 1.0 / max(1.0 - 1.0 / max(A1, 1.0), 0.12); // the band run is stretched over the pleat's own width
    let open = smoothstep(0.95, 1.35, A1);              // a pleat fades out as it pinches shut: no hot line
    let w = 0.06 * kx;                                  // the kernel: a fixed width on the wall
    let R = A1 + 1.5 * w;                               // no sheet point further than this can reach the pixel
    let fr = floor(state.time * 24.0) % 64.0;
    let jit = blue_noise(uv * state.resolution.xy + vec2<f32>(fr * 13.0, fr * 7.0)).x;
    let ds = 2.0 * R / 13.0;
    var E = 0.0;                                        // light landing on the pixel
    var B = 0.0;                                        // its band value, weighted by that light
    var T = 0.0;                                        // how many layers of sheet lie here
    var up = 0.0; var cp = 0.0; var ep = 0.0; var bp = 0.0;
    // The heat sits at a height that travels up and down each pleat; away from it the core cools.
    let yc = 0.45 + 0.3 * sin(t * 0.12 + 0.8 * X0);
    let hy = (yn - yc) / 0.4;
    let hb = 0.3 * (1.0 - exp(-hy * hy));
    for (var i = 0; i < 15; i = i + 1) {
        let s = X - R + ds * (f32(i) - 1.0 + jit);
        let sn = sin(s + p1);
        let cs = cos(s + p1);
        let u = (s + A1 * cs - X) / w;
        let c = smoothstep(-1.5, 1.5, u);               // the kernel's running total
        // r: 0 at the pleat's core, 1 at its fold edges. The square root makes the band run
        // even across the pleat's width (a sine crest is flat: without it, one flat colour).
        let r = max(1.0 - sn * cd - cs * sd, 0.0) * inv;
        let bs = min(sqrt(r) * (0.6 + 0.5 * r) + hb, 1.8);
        let tl = 1.0 - bs / 1.8;
        let es = exp(-1.3 * bs) * tl * tl;
        if (i > 0) {
            let du = abs(u - up);
            let tm = clamp((0.5 * (u + up) + 1.5) / 3.0, 0.0, 1.0);
            // a piece of sheet lying almost on one spot (a fold) takes the kernel's value there
            let ratio = select(abs(c - cp) / max(du, 1e-3), 2.0 * tm * (1.0 - tm), du < 0.3);
            let k = ratio * 0.5 * (es + ep);
            T += ratio;
            E += k;
            B += k * 0.5 * (bs + bp);
        }
        up = u; cp = c; ep = es; bp = bs;
    }
    T *= ds / w;
    let b = clamp(B / max(E, 1e-5), 0.0, 1.8);
    E *= ds / w;
    // A single layer is nearly dark: the light lives where the sheet doubles up. Layers add
    // less than in full, so a fold is brighter but never a hot line along its edge.
    let dbl = 0.25 + 0.75 * smoothstep(0.9, 2.2, T);
    let e = 10.0 * E * dbl * open / pow(max(T, 1.0), 0.75) * (1.0 + 0.15 * low + 0.6 * bump);
    // thermalHalo's colour schedule over the band value, and its energy -> colour curve.
    let span = 1.25 * spectrum + 1.4 * min(spectrum, 1.0);
    let h = hue - 0.65 * (1.0 - smoothstep(0.1, 0.42, b)) - span * smoothstep(0.15, 0.9, b) + 0.4 * sin(t * 0.09);
    let t0 = oklch(0.68, 0.26, h);
    let tint = t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
    let x = 2.2 * (1.0 - exp(-e * e / (e + 0.08) / 2.2));
    var col = vec3<f32>(1.0) - exp(-(tint + vec3<f32>(0.012)) * x);
    col = film(col, uv, grain * (1.0 + 0.3 * (1.0 - exp(-2.0 * state.audio_high * react))));
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        if (u32(f_param(10u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
