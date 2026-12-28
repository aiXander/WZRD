#import maps
#import clip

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

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let h = head_of(p);
    let donor = u32(f_param(1u) + 0.5);
    let size = f_param(3u);
    // life: every four bars it happens to one head after another
    let bar = fract(state.time * state.bpm / 240.0 / 4096.0) * 4096.0;
    let t = fract(bar / 4.0 - f32(h) * 0.09);
    let auto_k = smoothstep(0.40, 0.45, t) * (1.0 - smoothstep(0.90, 0.95, t)) * f_param(2u);
    let k = max(f_param(0u), auto_k);
    var o = vec4<f32>(0.0);
    if (k > 0.0) {
        let g = (h + donor) % 3u;
        let src_m = MOUTHS[g];
        for (var i = 0u; i < 5u; i++) {             // a mouth in every eye
            if (EHEAD[i] != h) { continue; }
            let e = EYES[i];
            let R = e.z * 1.55 * size;
            let q = (p - e.xy) / R;
            let l = length(q);
            let chew = 1.0 + 0.10 * sin(state.time * 6.0 + f32(i) * 2.0);
            let c = tap((src_m.xy + q * src_m.zw * vec2<f32>(1.28, 1.28 * chew)) / CAN).rgb;
            // set into the skin: a soft shadow round it, darker at the upper rim
            o = over(o, vec3<f32>(0.0), 0.55 * step(0.02, k) * exp(-max((l - k) * R, 0.0) / 3.0) * step(l - k, 0.35));
            o = over(o, c * mix(1.0, 0.35 + 0.65 * smoothstep(0.0, 0.30, k - l), 0.5 - 0.5 * q.y), cov((l - k) * R));
        }
        let m = MOUTHS[h];                          // and an eye in the mouth
        let e = EYES[array<u32, 3>(0u, 2u, 4u)[g]];
        let rad = m.zw * vec2<f32>(1.2, select(1.45, 1.12, h == 2u)) * size;
        let q = (p - m.xy) / rad;
        let l = length(q);
        let look = vec2<f32>(sin(state.time * 0.9), 0.3 * sin(state.time * 0.63)) * 0.16;
        let zoom = min(rad.x, rad.y * 1.25);
        let c = tap((e.xy + ((p - m.xy) / zoom - look) * e.z * 1.35) / CAN).rgb;
        o = over(o, vec3<f32>(0.0), 0.55 * step(0.02, k) * exp(-max((l - k) * rad.y, 0.0) / 3.0) * step(l - k, 0.35));
        o = over(o, c * mix(1.0, 0.35 + 0.65 * smoothstep(0.0, 0.25, k - l), 0.5 - 0.5 * q.y), cov((l - k) * rad.y));
    }
    let base = fx_in(uv);
    let held = surface_trio(vec3<f32>(1.0), uv, 5u).x;
    let col = mix(base.rgb, o.rgb + base.rgb * (1.0 - o.a), held) * f_param(4u);
    return vec4<f32>(max(col, vec3<f32>(0.0)), max(base.a, o.a * held)) * mask;
}
