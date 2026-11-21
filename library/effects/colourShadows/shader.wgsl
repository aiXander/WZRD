// colourShadows — a generator: coloured shadows. Three lamps of deep colour (a strong
// ember, a pink magenta and a dimmer royal blue by default) stand round the frame and throw
// wide, grainy pools of light that cross and mix; outside the pools the wall is black. Two
// large dark bodies float in front of the wall, wandering, turning, stretching and pinching.
// Each body throws one shadow per lamp, and the three shadows fall in three directions:
// where one lamp is blocked the wall shows the mix of the other two, where two are blocked
// the pure colour of the third, where all three, black. So a body is a black heart with a
// crisp edge on one side and soft fans of pure colour on the others, and along the edge
// that faces a lamp the light piles up into a hot ember limb. The lamps circle slowly and
// the shadows breathe in and out, so the bodies open into colour and close back into black.
// Framed on each region (its box) or once on the canvas.
// Audio (`react`): every kick throws the lamps outward, so the shadows leap away from the
// bodies and fall back as the hit decays, while the black hearts hold and the ember limb
// flares; bass lengthens the shadows and lifts the light; mids swing the shadows round;
// highs stir the grain.
// Dials (float order): 0 spread, 1 speed (integrated), 2 bodies, 3 hue, 4 spectrum,
// 5 react, 6 grain, 7 frame, 8 gain, 9-11 the surface-map trio.
#import noise
#import color

// A flowing sine warp: what makes the bodies and the pools irregular and alive.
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
// A hue at full strength: its brightest channel is 1.
fn tintf(h: f32) -> vec3<f32> {
    let t0 = oklch(0.68, 0.26, h);
    return t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
}
// One dark body: two soft sources (a, b: centre.xy, radius, in body sizes) in its own
// turned, stretched frame (fr: centre.xy, cos, sin; st = stretch; sz = size). Returns about
// the distance to its edge in frame units, < 0 inside. At size 0 it is nowhere.
fn body(x: vec2<f32>, fr: vec4<f32>, st: f32, sz: f32, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let e0 = (x - fr.xy) / max(sz, 1e-3);
    let e = vec2<f32>(fr.z * e0.x - fr.w * e0.y, (fr.w * e0.x + fr.z * e0.y) * st);
    let da = e - a.xy; let db = e - b.xy;
    let s = exp(-dot(da, da) / (a.z * a.z)) + exp(-dot(db, db) / (b.z * b.z));
    let q = max(-log(max(s, 1e-30) / 1.2), 0.0);
    return (sqrt(q + 0.14) - 0.8) * max(sz, 0.05) * 0.7;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let spread = f_param(0u);
    let bs = f_param(2u);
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
    let ext = min(vec2<f32>(hw, hh) / m, vec2<f32>(2.4));
    let p = (uv - ctr) * vec2<f32>(aspect, 1.0) / m;
    // Audio, compressed: a quiet signal (a low audio master) still moves the piece
    // clearly, a loud one does not run away. `on` is the kick, 0..1.2.
    let low = 1.2 * (1.0 - exp(-2.2 * state.audio_low * react));
    let on = 1.2 * (1.0 - exp(-2.2 * state.onset_low * react));
    let mid = 0.6 * (1.0 - exp(-2.2 * state.audio_mid * react));
    let high = 1.0 - exp(-1.5 * state.audio_high * react);

    // The two bodies, set up once (plain lets, no arrays: Metal rebuilds a function-scope
    // array on every call, which doubled the frame time). Sizes are capped so that at
    // `bodies` 1 neither can black out a whole frame, and the stretch is mild: a long
    // thin body reads as an object (a boot, a finger).
    let c0 = ext * 0.42 * vec2<f32>(sin(t * 0.09), sin(t * 0.071 + 1.0));
    let c1 = ext * 0.42 * vec2<f32>(sin(t * 0.11 + 2.9), sin(t * 0.084 + 2.7));
    let a0 = t * 0.04 + 0.9 * sin(t * 0.057);
    let a1 = t * 0.07 + 0.9 * sin(t * 0.057 + 2.0) + 1.3;
    let f0 = vec4<f32>(c0, cos(a0), sin(a0));
    let f1 = vec4<f32>(c1, cos(a1), sin(a1));
    let sa0 = vec3<f32>(0.5 * vec2<f32>(sin(t * 0.19), sin(t * 0.13)), (1.0 + 0.22 * sin(t * 0.23)));
    let sb0 = vec3<f32>(0.5 * vec2<f32>(sin(t * 0.24 + 2.3), sin(t * 0.17 + 1.1)), (1.0 + 0.22 * sin(t * 0.29 + 3.7)));
    let sa1 = vec3<f32>(0.6 * vec2<f32>(sin(t * 0.19 + 5.0), sin(t * 0.13 + 3.0)), (1.0 + 0.25 * sin(t * 0.23 + 1.0)));
    let sb1 = vec3<f32>(0.6 * vec2<f32>(sin(t * 0.24 + 7.3), sin(t * 0.17 + 4.1)), (1.0 + 0.25 * sin(t * 0.29 + 4.7)));
    let l = mix(p, turb(p * 0.9, t * 0.3) / 0.9, 0.65);
    let d0 = body(l, f0, 1.35, 0.7 * bs, sa0, sb0);
    let d1 = body(l, f1, 1.2, 0.5 * bs, sa1, sb1);

    var v = vec3<f32>(0.0);
    // How far the shadows fall from their bodies: it breathes (sep0), and a kick throws
    // them further (sep). Never quite 0: a body with no shadow at all is a flat cut-out.
    let sep0 = 0.05 + spread * (1.0 + 0.45 * sin(t * 0.21) + 0.2 * sin(t * 0.083 + 1.0));
    let sep = sep0 + spread * (0.5 * on + 0.15 * low);
    // The heart of each body is black whatever the music does: the body itself hides the
    // wall, as deep in from its edge as its three shadows overlap in silence. So a kick
    // throws colour out round a heart that holds, and does not dissolve it.
    let hs0 = sep0 * 0.68; let hs1 = sep0 * 1.19;
    let heart = smoothstep(-hs0 - 0.01, -0.4 * hs0 + 0.02, d0) * smoothstep(-hs1 - 0.01, -0.4 * hs1 + 0.02, d1);
    let emb = tintf(hue + 0.1);
    for (var j = 0; j < 3; j = j + 1) {
        let fj = f32(j);
        // Where lamp j stands (a direction round the frame); its shadows fall away from it.
        let a = t * 0.06 + fj * 2.094 + 0.7 * sin(t * 0.045 + fj * 1.9);
        let u = vec2<f32>(cos(a), sin(a));
        let o = sep * vec2<f32>(cos(a + mid), sin(a + mid)) * (0.7 + 0.3 * sin(t * 0.13 + fj * 2.2));
        // Its pool of light: brightest on its own side, irregular, dying away to black
        // well inside the frame. The lamps wax and wane, so the palette travels; the first
        // (ember) is the strongest and the third (blue) the dimmest: warm first.
        let pc = ext * 0.38 * u + ext * 0.18 * vec2<f32>(sin(t * 0.05 + fj), cos(t * 0.04 + fj * 2.0));
        let dp = (mix(p, l, 0.6) - pc) / ((ext * 0.35 + vec2<f32>(0.45)) * 0.8);
        let qd = dot(dp, dp);
        let pool = exp(-pow(qd, 1.2) * 1.1) * clamp(1.0 - qd / 3.2, 0.0, 1.0)
                 * (0.75 + 0.3 * sin(t * 0.11 + fj * 2.5)) * (1.3 - 0.3 * fj - 0.05 * fj * fj);
        // Each body's shadow from this lamp: crisp where it falls close, softer the
        // further it is thrown (the small body floats further from the wall).
        let lo0 = length(o) * 0.8;
        let lo1 = length(o) * 1.4;
        let e0 = body(l + o * 0.8, f0, 1.35, 0.7 * bs, sa0, sb0);
        let e1 = body(l + o * 1.4, f1, 1.2, 0.5 * bs, sa1, sb1);
        let lit = smoothstep(-0.009 - 0.09 * lo0, 0.03 + 0.3 * lo0, e0) * smoothstep(-0.009 - 0.09 * lo1, 0.03 + 0.3 * lo1, e1);
        // The limb: light piles up along the edge that faces this lamp, in ember whichever
        // lamp throws it. (e - d is how the body's distance changes toward the lamp: > 0 on
        // the facing side.) Wide and soft: a narrow one reads as a drawn rim line.
        let limb = exp(-max(d0, 0.0) / 0.3) * smoothstep(0.1, 0.9, (e0 - d0) / max(lo0, 0.03))
                 + exp(-max(d1, 0.0) / 0.3) * smoothstep(0.1, 0.9, (e1 - d1) / max(lo1, 0.03));
        // The lamp's hue: `spectrum` sets how far apart the three stand on the wheel
        // (1 = ember, magenta, royal blue); it cools toward the pool's tail.
        let h = hue - spectrum * (1.13 * fj + 0.085 * fj * (fj - 1.0)) + 0.25 * sin(t * 0.07 + fj)
              - 0.5 * smoothstep(0.1, 1.6, qd);
        v += pool * lit * (tintf(h) + emb * 1.5 * limb * (1.0 + 0.9 * on));
    }
    v *= 0.85 * (1.0 + 0.15 * low) * heart;
    var col = vec3<f32>(1.0) - exp(-v * 1.6);
    // Deepen the mixes: where all three lamps cross, the plain sum goes pale.
    let mn = min(col.r, min(col.g, col.b));
    col = max(col - vec3<f32>(0.45 * mn), vec3<f32>(0.0)) * (1.0 + 0.3 * mn);
    col = film(col, uv, grain * (1.0 + 0.6 * high));
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        if (u32(f_param(10u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
