#import maps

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

// limbs as two straight pieces, base -> middle -> tip (canvas px), and half width at base and tip
const LA = array<vec4<f32>, 6>(vec4<f32>(261.0, 246.0, 222.0, 246.0), vec4<f32>(341.0, 247.0, 384.0, 248.0), vec4<f32>(625.0, 250.0, 579.0, 214.0), vec4<f32>(722.0, 257.0, 779.0, 226.0), vec4<f32>(1028.0, 230.0, 1028.0, 195.0), vec4<f32>(1095.0, 229.0, 1095.0, 194.0));
const LB = array<vec4<f32>, 6>(vec4<f32>(183.0, 246.0, 15.0, 15.0), vec4<f32>(428.0, 250.0, 15.0, 15.0), vec4<f32>(512.0, 153.0, 25.0, 6.0), vec4<f32>(843.0, 193.0, 29.0, 6.0), vec4<f32>(1028.0, 160.0, 13.0, 13.0), vec4<f32>(1095.0, 159.0, 13.0, 13.0));
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let h = head_of(p);
    let grow = f_param(0u);
    let gap = f_param(1u);
    let curl = f_param(2u);
    let horn = min(grow * 2.0, 1.0);
    let skull = max(grow * 2.0 - 1.0, 0.0);
    var x = 0.0;                                      // px along the limb, negative over the skull
    var round = 0.0;                                  // -1..1 across it
    var on = 0.0;
    var hit = false;
    var near = 1e5;
    for (var j = h * 2u; j < h * 2u + 2u; j++) {
        let a = LA[j];
        let b = LB[j];
        near = min(near, distance(p, a.xy));
        let u1 = a.zw - a.xy;
        let u2 = b.xy - a.zw;
        let l1 = length(u1);
        let l2 = length(u2);
        let t1 = dot(p - a.xy, u1) / (l1 * l1);
        let t2 = dot(p - a.zw, u2) / (l2 * l2);
        if (t1 <= 0.0) { continue; }
        let far = t2 > 0.0;
        let along = select(min(t1, 1.0) * l1, l1 + t2 * l2, far);
        let n = select(vec2<f32>(-u1.y, u1.x) / l1, vec2<f32>(-u2.y, u2.x) / l2, far);
        let off = dot(p - a.zw, n);
        let hw = mix(b.z, b.w, clamp(along / (l1 + l2), 0.0, 1.0));
        if (abs(off) > hw + select(5.0, 1.5, h == 0u) - 5.0 * (1.0 - smoothstep(0.0, 14.0, along))) { continue; }
        hit = true;
        x = along;
        round = clamp(off / hw, -0.98, 0.98) * select(1.0, -1.0, j % 2u == 1u);
        on = cov(along - horn * (l1 + l2 + 12.0));
    }
    if (!hit) {                                       // second half of the dial: the rings run down over the whole head
        x = -near;
        on = cov(near - skull * 290.0) * step(0.001, skull);
        for (var i = 0u; i < 5u; i++) { let e = EYES[i]; on *= smoothstep(0.0, 2.0, length(p - e.xy) - e.z * 1.5); }
        let m = MOUTHS[h];
        on *= smoothstep(0.0, 0.05, length((p - m.xy) / (m.zw * 1.18)) - 1.0);
    }
    let wrap = asin(round) / 3.14159;                 // round the back of the horn
    let ph = x / gap + curl * wrap - i_param(3u) + 0.5 * wrap * wrap;
    let s = fract(ph);
    let w = f_param(4u);
    let e = 0.9 / gap;
    let k = smoothstep(0.0, e, s) * (1.0 - smoothstep(w - e, w, s));
    let ca = c_param(0u).rgb * c_param(0u).rgb;
    let cb = c_param(1u).rgb * c_param(1u).rgb;

    // boiled sugar: colour glows from inside, a sharp window light runs along the top, stripes stand a hair proud
    let rr = round * sign(LA[h * 2u].x - LB[h * 2u].x);
    let up = round * select(1.0, -1.0, p.x > select(select(1062.0, 676.0, h == 1u), 301.0, h == 0u));
    let body = select(1.0, 0.30 + 0.85 * sqrt(max(1.0 - round * round, 0.0)), hit);
    let step_e = smoothstep(0.0, 0.10, s) * (1.0 - smoothstep(w - 0.10, w, s));
    let groove = 1.0 - 0.45 * exp(-pow(min(min(s, 1.0 - s), abs(s - w)) * gap / 1.6, 2.0));
    var col = mix(cb, ca, k) * body * groove;
    let gl = select(0.0, exp(-pow((abs(round) - 0.42) * 9.0, 2.0)) * step(0.0, abs(rr)), hit);
    col += vec3<f32>(1.0, 0.98, 0.94) * gl * (0.35 + 0.45 * step_e) * step(0.0, up * 0.0 + round);
    // over the skull the bands glisten in a slow travelling light
    let t = fract(state.time * 0.11) * 420.0 - 60.0;
    col += vec3<f32>(1.0, 0.97, 0.9) * select(0.30 * exp(-pow((near - t) / 7.0, 2.0)), 0.0, hit);
    var o = vec4<f32>(0.0);
    o = over(o, col, on);
    // real coverage in alpha: black parts hide what plays underneath (row blend "alpha")
    let held = surface_trio(vec3<f32>(1.0), uv, 6u).x * mask;
    return vec4<f32>(max(o.rgb * f_param(5u), vec3<f32>(0.0)), clamp(o.a, 0.0, 1.0)) * held;
}
