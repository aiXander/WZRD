#import maps
#import clip
#import noise

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
// this show's heads, canvas px: eyes (x, y, radius), the head each belongs to, mouths (x, y, half width, half height)
const EYES = array<vec3<f32>, 5>(vec3<f32>(302.0, 282.0, 23.0), vec3<f32>(636.0, 319.0, 19.0), vec3<f32>(716.0, 319.0, 19.0), vec3<f32>(1024.0, 265.0, 15.5), vec3<f32>(1074.0, 264.0, 17.0));
const EHEAD = array<u32, 5>(0u, 1u, 1u, 2u, 2u);
const MOUTHS = array<vec4<f32>, 3>(vec4<f32>(296.0, 423.0, 40.0, 18.0), vec4<f32>(696.0, 468.0, 27.0, 16.0), vec4<f32>(1059.0, 389.0, 36.0, 48.0));
fn cov(d: f32) -> f32 { return 1.0 - smoothstep(-0.8, 0.8, d); }                    // d in px, one-pixel edge
fn falls(hi: f32, lo: f32, x: f32) -> f32 { return 1.0 - smoothstep(lo, hi, x); }
fn over(dst: vec4<f32>, c: vec3<f32>, a: f32) -> vec4<f32> { return vec4<f32>(c * a, a) + dst * (1.0 - a); }
fn head_of(p: vec2<f32>) -> u32 { return select(select(2u, 1u, p.x < 925.0), 0u, p.x < 470.0); }
fn ease_to(a: f32, b: f32, rate: f32) -> f32 { return a + (b - a) * (1.0 - exp(-rate * state.dt)); }

const LEN = array<f32, 5>(160.0, 162.0, 162.0, 152.0, 152.0);
const P0 = array<vec4<f32>, 5>(vec4<f32>(308.0, 325.0, 329.0, 318.0), vec4<f32>(640.0, 657.0, 668.0, 676.0), vec4<f32>(714.0, 717.0, 720.0, 728.0), vec4<f32>(1028.0, 1036.0, 1038.0, 1044.0), vec4<f32>(1076.0, 1083.0, 1086.0, 1078.0));
const TURN = array<f32, 5>(0.0, 0.42, 0.24, 0.34, 0.12);     // the sob at which each eye joins in
fn track(i: u32, s: f32) -> f32 {                             // x of the tear's way down past the nose, s 0..1
    let c = P0[i];
    let a = mix(c.x, c.y, smoothstep(0.0, 0.33, s));
    let b = mix(a, c.z, smoothstep(0.33, 0.66, s));
    return mix(b, c.w, smoothstep(0.66, 1.0, s));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let sob = f_param(0u);
    let hand = f_param(1u);
    let size = f_param(3u);
    let tint = c_param(0u).rgb * c_param(0u).rgb;
    let river = smoothstep(0.45, 1.0, sob);
    var o = vec4<f32>(0.0);
    for (var i = 0u; i < 5u; i++) {
        if (sob < TURN[i]) { continue; }
        let e = EYES[i];
        let y0 = e.y + e.z * 0.95;
        let s = (p.y - y0) / LEN[i];
        if (s < -0.35 || s > 1.1 || abs(p.x - e.x) > 60.0) { continue; }
        let x = p.x - track(i, clamp(s, 0.0, 1.0));
        if (river > 0.0 && s > -0.05) {              // a sheet of running water: it bends the look and carries bright threads
            let w = max(river * e.z * (0.85 + 0.45 * s) + 2.5 * (vnoise(vec2<f32>(p.y * 0.06 - state.time * 3.0, f32(i))) - 0.5) * 2.0, 0.5);
            let c = clamp(x / w, -1.2, 1.2);
            let flow = vec2<f32>(x * 0.16, p.y * 0.030 - state.time * 2.6);
            let n1 = vnoise(flow + f32(i) * 7.0);
            let n2 = vnoise(flow * vec2<f32>(2.3, 1.7) + 3.0);
            let look = tap((p + vec2<f32>(c * 7.0 + (n1 - 0.5) * 16.0, (n2 - 0.5) * 22.0 - 5.0)) / CAN).rgb;
            let thread = pow(1.0 - abs(2.0 * n1 - 1.0), 14.0) + 0.7 * pow(1.0 - abs(2.0 * n2 - 1.0), 16.0);
            let edge = smoothstep(0.55, 0.95, abs(c));
            let col = look * (0.85 - 0.45 * edge) + tint * (0.10 + 0.55 * edge * smoothstep(-0.2, 1.0, c)) + vec3<f32>(0.9, 0.97, 1.0) * thread * 0.8;
            o = over(o, col, cov(abs(x) - w) * smoothstep(-0.05, 0.03, s));
        }
        let f = fract(i_param(2u) + 0.37 * f32(i));
        var grow = smoothstep(0.02, 0.36, f);
        var fall = pow(clamp((f - 0.5) / 0.42, 0.0, 1.0), 1.8);
        if (hand > 0.0) { grow = min(hand * 5.0, 1.0); fall = clamp((hand - 0.2) / 0.8, 0.0, 1.0); }
        let r = e.z * 0.62 * size * grow * (1.0 - smoothstep(0.1, 0.5, river));
        if (r < 0.8) { continue; }
        let tremble = select(0.0, sin(state.time * 31.0), fall <= 0.0 && grow > 0.7);
        let cy = y0 + fall * (LEN[i] + 30.0);
        let c = vec2<f32>(track(i, clamp(fall, 0.0, 1.0)) + tremble * 0.7, cy);
        // wet trail: a narrow lens with a bright side
        let tw = r * 0.34;
        let wet = cov(abs(x) - tw) * step(y0, p.y) * step(p.y, cy) * step(0.001, fall);
        let bent = tap((p - vec2<f32>(x * 1.6, 0.0)) / CAN).rgb;
        o = over(o, bent * (1.0 - 0.35 * smoothstep(0.0, 1.0, x / tw)) + vec3<f32>(0.8) * exp(-pow((x + tw * 0.45) / 1.1, 2.0)), wet);
        let q = (p - c) / r;
        let up = max(-q.y, 0.0);
        let stretch = 0.62 - 0.18 * smoothstep(0.0, 0.4, fall);
        let shape = vec2<f32>(q.x / max(1.0 - 0.38 * up, 0.15), select(q.y, q.y * stretch, q.y < 0.0));
        let l = length(shape);
        let dd = (l - 1.0) * r;
        // shadow it throws on the face, light it focuses below it
        let sh = length(shape - vec2<f32>(0.16, 0.22));
        o = over(o, vec3<f32>(0.0), 0.5 * (1.0 - smoothstep(0.75, 1.25, sh)) * step(0.0, dd));
        // a drop is a lens: the look upside down and magnified, bent hard at the rim
        let bend = 1.0 / f_param(4u) + 1.3 * pow(min(l, 1.0), 5.0);
        let look = tap((c + (p - c) * vec2<f32>(bend, -bend)) / CAN).rgb;
        let dark = smoothstep(0.5, 1.0, l) * falls(0.5, -0.6, shape.x * 0.5 + shape.y);
        let caustic = smoothstep(0.35, 0.9, l) * smoothstep(0.15, 0.9, shape.y * 0.85 + shape.x * 0.4);
        o = over(o, look * (1.05 - 0.8 * dark) + (tint * 0.4 + vec3<f32>(0.6)) * caustic * 0.9 + tint * 0.05, cov(dd));
        o = over(o, vec3<f32>(1.0), cov((length((q - vec2<f32>(-0.36, -0.26)) * vec2<f32>(1.6, 1.0)) - 0.27) * r));
        o = over(o, vec3<f32>(1.0), 0.7 * cov((length(q - vec2<f32>(-0.42, 0.24)) - 0.09) * r));
    }
    let base = fx_in(uv);
    let held = surface_trio(vec3<f32>(1.0), uv, 6u).x;
    let col = mix(base.rgb, o.rgb + base.rgb * (1.0 - o.a), held) * f_param(5u);
    return vec4<f32>(max(col, vec3<f32>(0.0)), max(base.a, o.a * held)) * mask;
}
