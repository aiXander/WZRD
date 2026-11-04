// aura — light sources get a drawn halo instead of a soft bloom.
// Library footage effect. Audio: drive `spread`.
//
// A glow field from over-threshold light only: a 15-tap Gaussian Vogel disc out
// to `radius` (16 taps with the pixel's own). Everything brighter than `threshold` is
// the subject and passes through crisp; the falloff around it is cut into flat
// steps and/or thin rings of equal width (contours of the field, divided by its
// own derivative), shading from the light's colour toward `outer` as they leave
// it. `travel` lets the rings drift outward like ripples.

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

fn luma(c: vec3<f32>) -> f32 { return sqrt(max(dot(c, LUMA), 0.0)); }

// Mix two colours along the hue wheel (YIQ chroma angle), not through grey:
// orange to violet passes through red and magenta, staying saturated.
fn hue_mix(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    let to_yiq = mat3x3<f32>(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312);
    let to_rgb = mat3x3<f32>(1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703);
    let ya = to_yiq * a;
    let yb = to_yiq * b;
    let ha = atan2(ya.z, ya.y);
    var dh = atan2(yb.z, yb.y) - ha;
    dh = dh - 6.2831853 * floor((dh + 3.1415927) / 6.2831853);
    let h = ha + dh * t;
    let c = mix(length(ya.yz), length(yb.yz), t);
    let y = mix(ya.x, yb.x, t);
    return max(to_rgb * vec3<f32>(y, c * cos(h), c * sin(h)), vec3<f32>(0.0));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let threshold = clamp(f_param(0u), 0.05, 0.95);
    let radius = max(f_param(1u), 1.0);
    let spread = max(f_param(2u), 0.0);
    let bands = max(f_param(3u), 1.0);
    let style = u32(f_param(4u) + 0.5);
    let line_px = max(f_param(5u), 0.3);
    let travel = f_param(6u);
    let shift = clamp(f_param(7u), 0.0, 1.0);
    let halo = f_param(8u);
    let keep = clamp(f_param(9u), 0.0, 1.0);
    let floor_v = clamp(f_param(10u), 0.0, 0.5);
    let gain = f_param(11u);
    let outer = c_param(0u).rgb * c_param(0u).rgb;

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let inv_res = 1.0 / res;
    let c0 = fx_in(uv);
    let l0 = luma(c0.rgb);
    let src_thr = threshold * 0.6;
    // A 15-tap Vogel disc out to `radius`, Gaussian-weighted: how much light over
    // the threshold is near, and its colour. Spiral taps at distinct radii and
    // angles, so a small source gets a round halo, not a 4-way clover.
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0; i < 15; i = i + 1) {
        let fi = f32(i) + 0.5;
        let rr = sqrt(fi / 15.0);
        let ang = fi * 2.3999632;
        let c = tap(uv + vec2<f32>(cos(ang), sin(ang)) * (rr * radius) * inv_res).rgb;
        let e = max(luma(c) - src_thr, 0.0);
        let wt = exp(-2.0 * rr * rr);
        acc += vec4<f32>(c * e, e) * wt;
        wsum += wt;
    }
    let near = acc.a / wsum;
    // The glow field comes only from light over the threshold (the wall's own
    // brightness never makes rings): 1 on the subject, falling off around it.
    let subj = smoothstep(threshold, threshold + 0.08, l0);
    let field = max(subj, 1.0 - exp(-near / max(1.0 - src_thr, 1e-3) * spread * 4.0));
    // Bands live between the floor and the threshold; 0 at the floor, 1 at the subject.
    let x = clamp((field - floor_v) / max(1.0 - floor_v, 1e-3), 0.0, 1.0);
    let pos = x * bands + (state.time % 600.0) * travel;
    let w = fwidth(pos);      // before any return
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    if (x <= 0.0) { return vec4<f32>(0.0); }

    // The light's colour (from the rings, else the pixel's own).
    let lc = acc.rgb / max(acc.a, 1e-4);
    let own = c0.rgb / max(max(c0.r, max(c0.g, c0.b)), 1e-4);
    let light_rgb = select(own, lc / max(max(lc.r, max(lc.g, lc.b)), 1e-4), near > 1e-3);

    // Steps: flat brightness per band, stepping down outward (band 0 is the outermost).
    // Antialiased floor: the step edge ramps over one pixel.
    let k = floor(pos) + smoothstep(1.0 - min(w, 0.5), 1.0, fract(pos));
    let kx = clamp((k + 0.5 - (pos - x * bands)) / bands, 0.0, 1.0);   // band's place, 0 out .. 1 in
    let step_lvl = kx * kx;
    // Rings: equal-width lines on every band boundary.
    let dist = abs(fract(pos + 0.5) - 0.5) / max(w, 1e-4);
    let ring_l = 1.0 - smoothstep(line_px * 0.5, line_px * 0.5 + 1.0, dist);
    var lvl = step_lvl;
    if (style == 1u) { lvl = ring_l * (0.25 + 0.75 * sqrt(x)); }
    if (style == 2u) { lvl = step_lvl * 0.55 + ring_l * (0.25 + 0.75 * sqrt(x)) * 0.8; }
    // Fade the outermost band in, so the halo has no hard rim against black.
    lvl *= smoothstep(0.0, 1.5 / bands, x);

    let hue = hue_mix(light_rgb, outer * 1.6, 1.0 - mix(1.0, x, shift));
    var col = max(hue, vec3<f32>(0.0)) * lvl * halo;

    // The subject: crisp, its own colour.
    col = mix(col, c0.rgb, subj * keep);
    col = max(col, vec3<f32>(0.0));
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
}
