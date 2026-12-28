#import maps
#import clip
#import hash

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
const ZONE = array<vec2<f32>, 3>(vec2<f32>(60.0, 40.0), vec2<f32>(40.0, 32.0), vec2<f32>(54.0, 66.0));
fn syll(t: f32) -> f32 { return pow(abs(sin(t * 9.1) * 0.6 + sin(t * 5.7 + 1.3) * 0.5), 1.2) * smoothstep(-0.55, 0.05, sin(t * 1.13) + sin(t * 0.71 + 2.0) * 0.6); }
fn tick(i: u32) -> vec4<f32> {
    if (i > 2u) { return vec4<f32>(0.0); }
    let who = u32(f_param(0u) + 0.5);
    let bar = u32(floor(fract(state.time * state.bpm / 240.0 / 4096.0) * 2048.0));       // a turn is two bars
    var say = 1.0;
    if (who == 1u) { let r = h1(bar, 11u, 2u); say = select(0.10, 1.0, u32(r * 3.0) == i || r > 0.88); }
    if (who > 1u) { say = select(0.0, 1.0, who - 2u == i); }
    let sy = syll(fract(state.time / 3600.0) * 3600.0 * (1.0 + 0.13 * f32(i)) + 11.0 * f32(i));
    let loud = clamp(state.audio_mid * 0.9 + state.audio_low * 0.35 + state.onset_low * 0.5, 0.0, 1.2);
    let goal = clamp(f_param(1u) + say * (f_param(2u) * loud * (0.12 + 0.95 * sy) + f_param(3u) * sy), 0.0, 1.0);
    let s = slot(i).x;
    return vec4<f32>(ease_to(s, goal, select(13.0, 34.0, goal > s)), 0.0, 0.0, 0.0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let h = head_of(p);
    let m = MOUTHS[h];
    let z = ZONE[h];
    let q = p - m.xy;
    let a = slot(h).x;
    let big = MOUTHS[2];
    var o = vec4<f32>(0.0);
    if (h == 2u || f_param(4u) < 0.5) {              // a mouth that is open already: stretched wide, pinched small
        let n = q / z;
        if (abs(n.x) < 1.0 && abs(n.y) < 1.0) {
            let w = 1.0 - n.x * n.x;
            let g = mix(1.0, mix(0.36, 1.35, a), w * w);
            let wide = 1.0 + 0.10 * (a - 0.5) * w * (1.0 - n.y * n.y);
            o = vec4<f32>(tap((m.xy + vec2<f32>(q.x * wide, sign(q.y) * pow(max(abs(n.y), 1e-4), g) * z.y)) / CAN).rgb, 1.0);
        }
    } else {                                         // closed lips part; inside is the big mouth of this same look
        let W = min(m.z, 36.0) * 0.92 * f_param(5u) * (1.0 - 0.12 * a);
        let u = q.x / W;
        let H = select(30.0, 21.0, h == 1u) * a * f_param(5u);
        let f = pow(max(1.0 - u * u, 0.0), 0.62);
        let y = q.y + 1.0;
        let U = H * 0.42 * f;
        let L = H * f;
        if (y > -U && y < L && H > 0.4) {
            let v = (y + U) / max(U + L, 0.01);
            let inside = tap((big.xy + vec2<f32>(u * big.z * 0.66, mix(-0.72, 0.70, v) * big.w)) / CAN).rgb;
            let d = min(y + U, L - y);
            o = vec4<f32>(inside * (0.25 + 0.75 * smoothstep(0.0, 6.0, y + U)) * (0.45 + 0.55 * smoothstep(0.0, 2.5, d)), 1.0);
        } else {
            let gone = select(max(1.0 - (y - L) / z.y, 0.0) * L, -max(1.0 - (-U - y) / z.y, 0.0) * U, y < 0.0);
            let side = 1.0 + 0.10 * a * falls(1.5, 1.0, abs(u));
            if (abs(gone) > 0.05) {
                let d = select(y - L, -U - y, y < 0.0);
                o = vec4<f32>(tap((m.xy + vec2<f32>(q.x * side, q.y - gone)) / CAN).rgb * (1.0 + 0.22 * a * exp(-pow((d - 4.0) / 2.5, 2.0))), 1.0);
            }
        }
    }
    let base = fx_in(uv);
    let held = surface_trio(vec3<f32>(1.0), uv, 7u).x;
    let col = mix(base.rgb, o.rgb + base.rgb * (1.0 - o.a), held) * f_param(6u);
    return vec4<f32>(max(col, vec3<f32>(0.0)), max(base.a, o.a * held)) * mask;
}
