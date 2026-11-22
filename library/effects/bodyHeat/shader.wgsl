// bodyHeat: a thermal picture of the room. Whatever stands off the wall (speakers,
// curtains, ledges) is a hot body: a black core, and round it a soft, heavily grained
// halo that runs through ember red, orange, pink and lilac into a deep blue that
// dissolves into black. The halo is thermalHalo's, but its core is the room itself: the
// heat field is the depth map, read very soft at two sizes, so the bands hug the bodies,
// bridge between neighbours and creep outward over the wall behind them.
// No depth map: each region is the body (heat from its deepest point).
//
// Audio (`react`): bass swells the bodies' heat, every kick launches a ridge of light
// that rides out through the halo, highs stir the grain.
// Floats: 0 level, 1 spread, 2 speed (integrated), 3 wander, 4 hue, 5 spectrum, 6 react,
// 7 grain, 8 gain, 9-11 the surface-map trio.
#import noise
#import color

// A flowing sine warp: what keeps the bands' outline irregular and alive.
fn turb(p0: vec2<f32>, t: f32) -> vec2<f32> {
    var p = p0; var f = 1.6;
    var r = mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
    for (var i = 0; i < 4; i = i + 1) {
        let phase = f * (r * p).y + t + f32(i);
        p += 0.7 * vec2<f32>(r[0][0], r[1][0]) * sin(phase) / f;
        r = r * mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
        f *= 1.5;
    }
    return p;
}
// Film grain, 24 fps: single pixels plus soft clumps two and five pixels wide. Scaled by
// the light it sits on (black stays exactly 0), strongest in the mid light.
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
    let level = f_param(0u);
    let spread = max(f_param(1u), 0.02);
    let wander = f_param(3u);
    let hue = f_param(4u);
    let spectrum = f_param(5u);
    let react = f_param(6u);
    let grain = f_param(7u);
    let gain = f_param(8u);
    let amount = f_param(11u);
    let t = i_param(2u) * 2.2;
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let p = vec2<f32>(uv.x * aspect, uv.y);

    let low = 1.2 * (1.0 - exp(-2.2 * state.audio_low * react));
    let on = 1.2 * (1.0 - exp(-2.2 * state.onset_low * react));

    // The heat: the room's depth, read soft at two sizes through a slow warp, so the
    // field is smooth, swells round each body and never traces its outline exactly.
    let w = (turb(p * 1.6, t * 0.3) - p * 1.6) * 0.035 * wander;
    let wuv = uv + vec2<f32>(w.x / aspect, w.y);
    var heat = 0.0;
    if (depth_bound()) {
        heat = 0.55 * surface_depth(wuv, 0.06) + 0.45 * surface_depth(wuv, 0.2);
    } else {
        heat = region_inset(uv);
    }
    let nz = vnoise(p * 0.9 + vec2<f32>(-t * 0.04, t * 0.03) + vec2<f32>(40.0, 7.0));
    heat += wander * 0.1 * (nz - 0.5) + 0.03 * sin(t * 0.31) + 0.02 * sin(t * 0.13 + 2.0) + 0.06 * low;

    // Thick on one side of a body, thin on the other; the thick side turns.
    let ang = t * 0.17 + 1.2 * sin(t * 0.05) + 0.8 * state.audio_mid * react;
    let pc = p - vec2<f32>(aspect * 0.5, 0.5);
    let side = dot(pc, vec2<f32>(cos(ang), sin(ang))) / (length(pc) + 0.35);
    let wk = clamp(0.8 + 0.3 * side + 0.6 * (nz - 0.5), 0.35, 1.4);
    // b: 0 at a body's edge, 1 where the bands end; the blue tail runs on to 1.8.
    let b = (level - heat) / (spread * wk * (1.0 + 0.14 * on));
    let bp = max(b, 0.0);

    // A kick launches its own ridge of light from the bodies' edge; it rides outward
    // as the hit decays, and ember bleeds a little way into the core.
    let since = pow(clamp(1.0 - on, 0.0, 1.0), 0.7);
    let front = (bp - 0.04 - 0.95 * since) / 0.11;
    let ridge = exp(-front * front) * on * (0.3 + 0.7 * smoothstep(0.0, 0.22, since));
    let rim = exp(-bp * 7.0) * on;
    let rise = smoothstep(-0.08 - 0.1 * min(on, 1.0), 0.16, b);
    let tail = clamp(1.0 - b / 1.8, 0.0, 1.0);
    let e = rise * rise * exp(-1.3 * bp) * tail * tail * 5.0 * (0.6 + 0.42 * wk)
          * (1.0 + 0.15 * low + 0.6 * ridge + 0.3 * rim);

    // The bands: ember held at the edge, the warm body, a fast turn through pink and
    // lilac, a deep royal blue. They creep outward, and the palette drifts.
    let span = 1.25 * spectrum + 1.4 * min(spectrum, 1.0);
    let far = smoothstep(0.55, 1.0, b);
    let h = hue - 0.65 * (1.0 - smoothstep(0.1, 0.42, b))
          - span * smoothstep(0.15, 0.9, b)
          - spectrum * 0.3 * sin(6.0 * min(bp, 1.0) - t * 0.45 + 3.0 * nz) * (1.0 - smoothstep(0.8, 1.2, b))
          + 0.55 * (ridge + rim) + 0.4 * sin(t * 0.09) * (1.0 - 0.7 * far);
    let t0 = oklch(0.68, 0.26, h);
    let pb = (b - 0.34) / 0.2;
    let tint = mix(t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3)), vec3<f32>(1.0), 0.06 * exp(-pb * pb));
    let x = 2.2 * (1.0 - exp(-e * e / (e + 0.08) / 2.2));
    var col = vec3<f32>(1.0) - exp(-(tint + vec3<f32>(0.012)) * x);
    col = film(col, uv, grain * (1.0 + 0.5 * state.audio_high * react));
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        if (u32(f_param(10u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
