// satinDrape: a sheet of satin laid over the room and lit by one low lamp. The cloth is a
// slow height field of broad folds, and the room's own relief tilts it, so the
// sheet hangs over the speakers and curtains and its folds break on them. The lamp
// circles low: crests facing it glow ember, the light turns pink and lilac as the cloth
// turns away and ends in a deep blue before the shadow side goes black. Heavy film grain.
//
// Audio (`react`): bass deepens the folds, a kick sends one swell through the cloth from
// the middle, highs stir the grain.
// Floats: 0 folds, 1 depth, 2 drape, 3 speed (integrated), 4 lamp (orbits/min,
// integrated), 5 height, 6 sheen, 7 hue, 8 spectrum, 9 react, 10 grain, 11 gain,
// 12-14 the surface-map trio.
#import noise
#import color

const TAU: f32 = 6.2831853;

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

// The cloth's height at p (square units, y down).
fn cloth(p: vec2<f32>, a: f32, folds: f32, t: f32, swell: f32, kick_r: f32, kick: f32) -> f32 {
    // Stretched, so the folds run long, like hanging cloth, not round like hills.
    let q = turb(vec2<f32>(p.x + 0.35 * p.y, p.y * 0.4) * folds, t * 0.25);
    var h = 0.5 * sin(q.x * 2.1 + 0.8 * sin(q.y * 1.3 + t * 0.11))
          + 0.32 * sin(q.y * 2.9 - q.x * 1.1 + t * 0.17)
          + 0.18 * sin((q.x + q.y) * 4.3 - t * 0.23);
    h *= (1.0 + 0.5 * swell) / folds;
    // A kick: one swell runs out through the cloth from the middle.
    let r = length(p - vec2<f32>(a * 0.5, 0.5));
    let kd = (r - kick_r) / 0.12;
    h += 0.05 * kick * exp(-kd * kd);
    return h;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let folds = max(f_param(0u), 0.2);
    let depth = f_param(1u);
    let drape = f_param(2u);
    let height = max(f_param(5u), 0.03);
    let sheen = f_param(6u);
    let hue = f_param(7u);
    let spectrum = f_param(8u);
    let react = f_param(9u);
    let grain = f_param(10u);
    let gain = f_param(11u);
    let amount = f_param(14u);
    let t = i_param(3u) * 2.2;
    let a = state.resolution.x / max(state.resolution.y, 1.0);
    let p = vec2<f32>(uv.x * a, uv.y);

    let low = 1.2 * (1.0 - exp(-2.2 * state.audio_low * react));
    let on = 1.2 * (1.0 - exp(-2.2 * state.onset_low * react));
    let kick_r = pow(clamp(1.0 - on, 0.0, 1.0), 0.7) * 1.3;

    let e0 = 0.012;
    let h0 = cloth(p, a, folds, t, low, kick_r, on);
    let hx = cloth(p + vec2<f32>(e0, 0.0), a, folds, t, low, kick_r, on);
    let hy = cloth(p + vec2<f32>(0.0, e0), a, folds, t, low, kick_r, on);
    let g = vec2<f32>(hx - h0, hy - h0) / e0 * depth * 0.7;
    var n = vec3<f32>(-g.x, g.y, 1.0);                     // y up
    if (drape > 0.0) {
        // The room under the cloth: its relief tilts the sheet where it hangs over things
        // (one soft normal read, in place of the depth's slope taken three times).
        let nw = surface_normal(uv, 0.03);
        n += vec3<f32>(nw.xy / max(nw.z, 0.25) * drape * 5.0, 0.0);
    }
    n = normalize(n);

    let w = i_param(4u) / 60.0 * TAU + 0.6;
    let l = normalize(vec3<f32>(cos(w), sin(w), height));
    let ndl = dot(n, l);
    // lit: 1 where the cloth looks straight at the lamp, 0 a little past edge on, so
    // the light crosses each fold as one long gradient and the blue reaches into the shade.
    let lit = clamp((ndl + 0.3) / 1.3, 0.0, 1.0);
    let hv = normalize(l + vec3<f32>(0.0, 0.0, 1.0));
    let spec = pow(max(dot(n, hv), 0.0), 10.0) * sheen;
    let e = pow(lit, 2.4) * 1.25 * (1.0 + 0.3 * low + 0.5 * on) + spec * 1.4 * lit;

    // Colour by how the cloth faces the lamp: ember on the crests, through pink and
    // lilac to a deep blue where it turns away.
    let span = 1.25 * spectrum + 1.4 * min(spectrum, 1.0);
    let away = 1.0 - smoothstep(0.3, 0.95, lit);
    let hh = hue + 0.35 * smoothstep(0.8, 1.0, lit) - 0.45 * spec - span * away + 0.35 * sin(t * 0.09);
    let t0 = oklch(0.68, 0.26, hh);
    let tint = t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
    let x = 2.4 * (1.0 - exp(-e * e / (e + 0.1) / 2.4));
    var col = vec3<f32>(1.0) - exp(-(tint + vec3<f32>(0.012)) * x);
    col = film(col, uv, grain * (1.0 + 0.5 * state.audio_high * react));
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
        if (u32(f_param(13u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
