// thermalHalo — a generator: a soft, grainy halo of light round a black core, like a
// thermal picture of something very hot or the colours of a thin film. The core is the
// hottest part of a wandering heat field, so it breathes, stretches and pinches in two;
// its edge is a little ragged, with a notch or a red lump biting in here and there.
// Going out from its edge the light runs through the colour bands (a held ember red,
// orange, salmon, pink, lilac, a deep royal blue) and the blue dissolves over a long
// tail into black; the halo is thick on one side of the core and thin on the other,
// and the thick side turns slowly.
// Framed on each region (its centroid, stretched along its long side) or once on the canvas.
// Audio (`react`): bass opens the core and lifts the light; every kick lets ember bleed
// into the core's edge, pushes the bands outward and launches its own ridge of light
// that rides out through the halo as the hit decays; mids swing the thick side; highs
// stir the grain.
// Dials (float order): 0 size, 1 speed (integrated), 2 wander, 3 hue, 4 spectrum,
// 5 react, 6 grain, 7 frame, 8 gain, 9-11 the surface-map trio.
#import noise
#import color

// A flowing sine warp: what makes the outline irregular and alive.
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
// Film grain, 24 fps: single pixels plus soft clumps two and five pixels wide, so it
// reads as film and not as white noise. Scaled by the light it sits on (black stays
// exactly 0), strongest in the mid light.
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
    let size = f_param(0u);
    let wander = f_param(2u);
    let hue = f_param(3u);
    let spectrum = f_param(4u);
    let react = f_param(5u);
    let grain = f_param(6u);
    let gain = f_param(8u);
    let amount = f_param(11u);
    let t = i_param(1u) * 2.2;
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var bb = region_bbox();
    var ctr = region_centroid();
    if (f_param(7u) > 0.5) { bb = vec4<f32>(0.0, 0.0, 1.0, 1.0); ctr = vec2<f32>(0.5); }
    let hw = 0.5 * (bb.z - bb.x) * aspect;
    let hh = 0.5 * (bb.w - bb.y);
    let m = max(min(hw, hh), 1e-3);                     // the frame's short half-side
    let el = clamp(max(hw, hh) / m, 1.0, 2.4);          // how elongated the frame is
    var p = (uv - ctr) * vec2<f32>(aspect, 1.0) / (m * size);
    if (hw > hh) { p = vec2<f32>(p.y, p.x); }           // the long axis is p.y
    let th = 0.2 + wander * (0.45 * sin(t * 0.11) + 0.25 * sin(t * 0.047 + 1.0));
    let cs = cos(th); let sn = sin(th);
    let l0 = vec2<f32>(cs * p.x - sn * p.y, sn * p.x + cs * p.y);
    let l = mix(l0, turb(l0 * 1.2, t * 0.3) / 1.2, 0.6 * wander);

    // Audio, compressed: a quiet signal (a low audio master) still moves the piece
    // clearly, a loud one does not run away. `on` is the kick, 0..1.2.
    let low = 1.2 * (1.0 - exp(-2.2 * state.audio_low * react));
    let on = 1.2 * (1.0 - exp(-2.2 * state.onset_low * react));
    // The heat: four soft sources strung along the long axis, each wandering and breathing.
    // The string never grows longer than the sources can bridge: spread further they
    // read as a row of round holes, not one core.
    let ls = min((el - 1.0) * 1.1 + 0.15, 0.75);
    var s = 0.0;
    var sref = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let fi = f32(i);
        let a = (fi - 1.5) / 1.5 * ls;
        let c = vec2<f32>(wander * 0.34 * sin(t * (0.19 + 0.05 * fi) + fi * 2.3),
                          a + wander * 0.28 * sin(t * (0.13 + 0.04 * fi) + fi * 1.1));
        let r = 0.36 * (1.0 + 0.25 * sin(t * (0.23 + 0.06 * fi) + fi * 3.7));
        let d = l - c;
        s += exp(-dot(d, d) / (r * r));
        sref += exp(-a * a / 0.1296);
    }
    // q: how far out of the heat, squared, in source radii. The core is everything within
    // `open` of the hottest part: it breathes, and bass opens it.
    let q = max(-log(max(s, 1e-30) / (sref * 1.15)), 0.0);
    let open = clamp(0.66 + 0.18 * sin(t * 0.31) + 0.075 * sin(t * 0.13 + 2.0) + 0.19 * low, 0.0, 0.95);
    let d0 = sqrt(q + 0.14) - sqrt(open * open + 0.14);
    // The core's edge is a little ragged: here and there a dark notch pushes out into
    // the light or a red lump bites in. Sparse, shallow and soft, and only near the
    // edge (deeper or busier and the core starts to read as a figure).
    let nr = vnoise(l0 * 3.2 + vec2<f32>(t * 0.07, -t * 0.05) + vec2<f32>(3.0, 19.0));
    let bite = smoothstep(0.66, 0.98, nr) - smoothstep(0.66, 0.98, 1.0 - nr);
    let dd = d0 + 0.13 * bite * exp(-abs(d0) * 2.5);
    // Thick on one side, thin on the other; the thick side turns. A kick widens it all.
    let ang = t * 0.17 + 1.2 * sin(t * 0.05) + 0.8 * state.audio_mid * react;
    let side = dot(l0, vec2<f32>(cos(ang), sin(ang))) / (length(l0) + 0.35);
    let nz = vnoise(l0 * 0.8 + vec2<f32>(-t * 0.04, t * 0.03) + vec2<f32>(40.0, 7.0));
    let wk = clamp(0.75 + 0.45 * side + 0.5 * (nz - 0.5), 0.3, 1.4);
    let b = dd / (1.4 * wk * (1.0 + 0.14 * on));        // 0 at the core's edge, 1 where the bands end; the blue tail runs on to 1.8
    let bp = max(b, 0.0);
    // A kick: ember bleeds a little way into the core (never across it: the black
    // centre is what the piece is), the rim heats, and the hit launches its own ridge
    // of light. `1 - on` is the time since the hit, so the ridge leaves the core's edge
    // when the kick lands and rides out as it decays, whatever the transport's BPM.
    // The ridge swells as it leaves the edge, so a hit moves light and does not blink it
    // (a wider push or a hotter rim reads as a flash on the one big halo of the Canvas frame).
    let since = pow(clamp(1.0 - on, 0.0, 1.0), 0.7);
    let front = (bp - 0.04 - 0.95 * since) / 0.11;
    let ridge = exp(-front * front) * on * (0.3 + 0.7 * smoothstep(0.0, 0.22, since));
    let rim = exp(-bp * 7.0) * on;
    let rise = smoothstep(-0.08 - 0.1 * min(on, 1.0), 0.16, b);
    // The light dies away before the frame's edge: no cut where the halo leaves its box.
    let ed = min(min(uv.x - bb.x, bb.z - uv.x) * aspect, min(uv.y - bb.y, bb.w - uv.y)) / m;
    let fade = smoothstep(0.0, 0.3, ed);
    // Brightness across the halo: a long exponential tail that reaches zero slowly, so
    // the blue dissolves and no outer edge can be traced.
    let tail = clamp(1.0 - b / 1.8, 0.0, 1.0);
    let e = rise * rise * exp(-1.3 * bp) * tail * tail * 5.0 * (0.6 + 0.42 * wk)
          * (1.0 + 0.15 * low + 0.6 * ridge + 0.3 * rim) * fade;
    // The bands: ember red held at the edge, the hue holding in the warm body, turning
    // fast through pink and lilac, and holding again in a deep royal blue. They creep outward.
    // The palette drifts warmer and cooler, least in the rim, which stays royal blue.
    // (`spectrum` 1 = 2.65 radians of hue across the halo; past 1 it gains more slowly.)
    let span = 1.25 * spectrum + 1.4 * min(spectrum, 1.0);
    let far = smoothstep(0.55, 1.0, b);
    let h = hue - 0.65 * (1.0 - smoothstep(0.1, 0.42, b))
          - span * smoothstep(0.15, 0.9, b) - spectrum * 0.3 * sin(6.0 * min(bp, 1.0) - t * 0.45 + 3.0 * nz) * (1.0 - smoothstep(0.8, 1.2, b))
          + 0.55 * (ridge + rim) + 0.4 * sin(t * 0.09) * (1.0 - 0.7 * far);
    // Energy -> colour: the tint at full strength, a trace paler in the salmon band; the
    // energy is capped, so the hottest light stays a tint of its hue and never goes white.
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
