#import maps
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

const DOWN = array<f32, 3>(52.0, 24.0, 66.0);        // the Bull's is absurdly small
const UPLEN = array<f32, 3>(146.0, 158.0, 128.0);    // but every one of them can lick its own eye
const WIDE = array<f32, 3>(16.0, 8.0, 19.0);
fn along(h: u32, s: f32, rude: f32, lick: f32, flap: f32) -> vec2<f32> {
    let wave = flap * s * s * sin(state.time * 19.0 - s * 4.0 + f32(h));
    let sway = sin(state.time * 1.7 + f32(h) * 2.0) * 5.0 * s;
    let dn = vec2<f32>(sway + wave * 9.0, DOWN[h] * rude * s + wave * 3.0);
    let sd = array<f32, 3>(34.0, 40.0, 27.0)[h];
    let tip = sin(state.time * 5.0) * 7.0 * s;
    // out over the lip, round the nose, up to the eye
    let k = 1.0 - s;
    let L = UPLEN[h] * rude;
    let bez = 3.0 * k * k * s * vec2<f32>(sd * 1.5, 34.0) + 3.0 * k * s * s * vec2<f32>(sd * 1.5, -L * 0.62) + s * s * s * vec2<f32>(select(4.0, 18.0, h == 1u), -L);
    let up = bez + vec2<f32>(tip * s + wave * 6.0, 0.0);
    return mix(dn, up, lick);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let h = head_of(p);
    let m = MOUTHS[h];
    let life = f_param(3u);
    // life: it slips out, shows itself, goes back in; each head at its own time
    let c = fract(state.time / (4.5 + 0.9 * f32(h)) + 0.31 * f32(h));
    let peek = smoothstep(0.05, 0.12, c) * (1.0 - smoothstep(0.62, 0.68, c));
    let rude = max(f_param(0u), life * peek);
    let lick = smoothstep(0.0, 1.0, f_param(1u));
    let flap = f_param(2u) * (0.6 + 0.8 * state.onset_low);
    let size = f_param(4u);
    let pink = c_param(0u).rgb * c_param(0u).rgb;
    var o = vec4<f32>(0.0);
    if (rude > 0.01 && abs(p.x - m.x) < 95.0) {
        let base = m.xy + vec2<f32>(0.0, select(-7.0, -8.0, h == 2u));

        // the dark throat behind it, fading into the look
        let hole = vec2<f32>(WIDE[h] * 1.5, WIDE[h] * 0.62) * size * vec2<f32>(1.0, min(rude * 4.0, 1.0));
        let hd = length((p - base) / hole);
        o = over(o, vec3<f32>(0.035, 0.0, 0.006), 1.0 - smoothstep(0.80, 1.12, hd));
        var best = 1e5;
        var shadow = 1e5;
        var bs = 0.0;
        var side = 0.0;
        var a = along(h, 0.0, rude, lick, flap);
        for (var j = 1; j <= 16; j++) {
            let s1 = f32(j) / 16.0;
            let b = along(h, s1, rude, lick, flap);
            let ab = b - a;
            let ap = p - base - a;
            let t = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-3), 0.0, 1.0);
            let v = ap - ab * t;
            let s = s1 - (1.0 - t) / 16.0;
            let w = WIDE[h] * size * mix(1.0, 0.72, lick) * (0.86 + 0.26 * sin(s * 2.6)) * min(rude * 5.0, 1.0);
            let dl = length(v) - w;
            shadow = min(shadow, length(v - vec2<f32>(3.0, 4.0)) - w);
            if (dl < best) { best = dl; bs = s; side = clamp((ab.x * v.y - ab.y * v.x) / max(length(ab) * w, 1e-3), -1.0, 1.0); }
            a = b;
        }
        let lipcut = max(smoothstep(-3.0, 4.0, p.y - base.y), lick);
        o = over(o, vec3<f32>(0.0), 0.6 * (1.0 - smoothstep(-3.0, 6.0, shadow)) * lipcut);
        // flesh: a rounded slab with a groove, buds, and a wet shine that breaks on them
        let len = select(DOWN[h], UPLEN[h], lick > 0.5) * max(rude, 0.1);
        let g = vec2<f32>(side * WIDE[h], bs * len);
        let buds = vnoise(g * 0.34) * 0.65 + vnoise(g * 0.7 + 9.0) * 0.35;
        let depth = clamp(-best / (WIDE[h] * size * 0.75), 0.0, 1.0);
        let round = sqrt(depth * (2.0 - depth));
        let groove = exp(-side * side * 60.0) * falls(0.95, 0.75, bs);
        var col = pink * (0.16 + 0.84 * round) * (0.86 + 0.24 * buds) * (1.0 - 0.5 * groove);
        col *= mix(0.12, 1.0, smoothstep(0.0, 0.30, bs));
        col += pink * vec3<f32>(0.35, 0.04, 0.04) * (1.0 - round);
        let shine = exp(-pow((side + 0.42) * 5.0, 2.0)) + 0.55 * exp(-pow((side - 0.38) * 6.5, 2.0));
        let wet = (0.35 + 0.65 * smoothstep(0.35, 0.65, buds)) * shine * smoothstep(0.12, 0.4, bs) * round;
        col += vec3<f32>(1.0, 0.93, 0.92) * (wet * 0.42 + 0.8 * exp(-dot(vec2<f32>(side + 0.25, (bs - 0.86) * 5.0), vec2<f32>(side + 0.25, (bs - 0.86) * 5.0)) * 9.0));
        o = over(o, col, cov(best) * lipcut);
    }
    // real coverage in alpha: black parts hide what plays underneath (row blend "alpha")
    let held = surface_trio(vec3<f32>(1.0), uv, 6u).x * mask;
    return vec4<f32>(max(o.rgb * f_param(5u), vec3<f32>(0.0)), clamp(o.a, 0.0, 1.0)) * held;
}
