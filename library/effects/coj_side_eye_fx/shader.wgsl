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

// where to read the look for a pixel n (zone units, |n| < 1) of an eye whose lids are k shut and meet on a low arc
fn lid_warp(n: vec2<f32>, k: f32) -> vec2<f32> {
    let hx = sqrt(max(1.0 - n.x * n.x, 1e-4));
    let seam = 0.30 * k * hx;
    let up = n.y < seam;
    let t = select((n.y - seam) / (hx - seam), (seam - n.y) / (seam + hx), up);          // 0 on the seam, 1 at the zone's edge
    let y = pow(clamp(t, 1e-4, 1.0), mix(1.0, 0.13, k)) * hx;
    return vec2<f32>(n.x, select(y, -y, up));
}
fn lid_shade(n: vec2<f32>, k: f32, zone: f32) -> f32 {
    let hx = sqrt(max(1.0 - n.x * n.x, 1e-4));
    let d = (n.y - 0.30 * k * hx) * zone;                                                // px below the seam
    let crease = exp(-abs(d) / select(1.6, 3.2, d < 0.0)) * falls(1.0, 0.72, abs(n.x));
    let ball = exp(-dot(n - vec2<f32>(-0.12, -0.28), n - vec2<f32>(-0.12, -0.28)) * 7.0);
    let fold = exp(-pow((length(n * vec2<f32>(1.0, 1.15)) - 0.78) * 9.0, 2.0)) * falls(0.1, -0.4, n.y);
    return (1.0 - 0.9 * k * crease) * (1.0 + 0.40 * k * ball) * (1.0 - 0.38 * k * fold);
}
fn lid(p: vec2<f32>, i: u32, k: f32, size: f32) -> vec4<f32> {
    if (k <= 0.01) { return vec4<f32>(0.0); }
    let e = EYES[i];
    let R = e.z * array<f32, 5>(1.42, 1.5, 1.5, 1.4, 1.36)[i] * size;
    let q = p - e.xy;
    let n = q / R;
    if (dot(n, n) >= 1.0) { return vec4<f32>(0.0); }
    let hx = sqrt(1.0 - n.x * n.x);
    let edge = mix(-hx, 0.50 * hx, k);                                                    // the lid's lower edge
    let d = (n.y - edge) * R;
    // skin of this same look: the cheek beside the nose, turned over so it joins on
    let cheek = array<vec2<f32>, 5>(vec2<f32>(0.0, 1.05), vec2<f32>(0.95, 1.15), vec2<f32>(-0.45, 1.15), vec2<f32>(0.85, 1.35), vec2<f32>(0.0, 1.35))[i];
    let skin = tap((e.xy + cheek * R + vec2<f32>(q.x * 0.62, (edge * R - q.y) * 0.55)) / CAN).rgb;
    let z = sqrt(max(1.0 - dot(n, n), 0.0));
    let light = 0.50 + 0.62 * z + 0.30 * dot(n, vec2<f32>(-0.3, -0.6)) - 0.55 * exp(d / 2.2);
    let shine = 0.22 * exp(-dot(n - vec2<f32>(-0.22, edge - 0.45), n - vec2<f32>(-0.22, edge - 0.45)) * 16.0);
    let fold = 1.0 - 0.55 * exp(-pow((length(n) - 0.93) * 11.0, 2.0)) * falls(0.25, -0.2, n.y);
    var o = vec4<f32>(0.0);
    o = over(o, vec3<f32>(0.0), 0.72 * exp(-max(d, 0.0) / (2.0 + 2.5 * (1.0 - k))) * cov((length(n) - 0.97) * R));   // its shadow on the eye
    o = over(o, skin * max(light, 0.0) * fold + skin * shine + vec3<f32>(0.10) * shine, cov(d) * falls(1.0, 0.95, length(n)));
    // when shut, the lower lid's rim closes on it
    let low = tap((e.xy + cheek * R + vec2<f32>(q.x * 0.62, (q.y - edge * R) * 0.55)) / CAN).rgb;
    let kk = smoothstep(0.72, 1.0, k);
    o = over(o, low * (0.55 + 0.45 * smoothstep(0.0, 5.0, d)), kk * cov(-d + 1.4) * falls(1.0, 0.95, length(n)));
    // lash line, thick in the middle, thin at the corners: it has to read across a bar
    o = over(o, skin * 0.03, cov(abs(d) - mix(0.6, 0.13 * R, k) * sqrt(max(1.0 - n.x * n.x * 1.12, 0.0))) * falls(1.0, 0.96, length(n)));
    return o;
}
fn puppet_eye(p: vec2<f32>, i: u32, look: vec2<f32>, shut: f32, swell: f32, size: f32) -> vec4<f32> {
    let e = EYES[i];
    let Z = e.z * array<f32, 5>(1.75, 1.9, 1.9, 1.55, 1.5)[i] * size;
    let n = (p - e.xy) / Z;
    let r2 = dot(n, n);
    if (r2 >= 1.0) { return vec4<f32>(0.0); }
    var m = lid_warp(n, shut);
    let w = 1.0 - min(dot(m, m), 1.0);
    m = m * (1.0 - swell * 0.42 * w);
    var q = m * Z;
    // the ball rolls inside its own rim: only the middle travels
    let b = q / (e.z * 1.22 * size);
    let roll = max(1.0 - dot(b, b), 0.0);
    q -= look * e.z * 0.62 * size * roll * roll;
    let c = tap((e.xy + q) / CAN).rgb;
    return vec4<f32>(c * lid_shade(n, shut, Z), 1.0) * falls(1.0, 0.94, sqrt(r2));
}
const HEADPT = array<vec2<f32>, 3>(vec2<f32>(300.0, 300.0), vec2<f32>(676.0, 330.0), vec2<f32>(1050.0, 290.0));
fn tick(i: u32) -> vec4<f32> {
    if (i > 4u) { return vec4<f32>(0.0); }
    let s = slot(i);
    let h = EHEAD[i];
    var v = u32(f_param(0u) + 0.5);                 // 0 nobody, 1-3 a head, 4 the bar
    let life = f_param(1u);
    if (v == 0u && life > 0.0) {                    // left alone they gossip: each head picks somebody, now and then
        let per = mix(7.0, 1.6, life);
        let n = u32(floor(state.time / per + f32(h) * 0.37)) % 4096u;
        let r = h1(n, h, 7u);
        v = select(1u + (h + 1u + u32(r * 2.6) % 2u) % 3u, select(4u, 0u, r > 0.9), r > 0.72);
    }
    let e = EYES[i].xy;
    var g = vec2<f32>(0.0);
    var wide = 0.0;
    if (v == 4u) { g = vec2<f32>(700.0, 1000.0) - e; g = g / length(g); }
    else if (v > 0u && v - 1u == h) { wide = 1.0; }
    else if (v > 0u) { g = HEADPT[v - 1u] - e; g = g / length(g); }
    let rate = array<f32, 3>(9.0, 14.0, 22.0)[h];   // the Believer catches on last
    return vec4<f32>(ease_to(s.x, g.x, rate), ease_to(s.y, g.y, rate), ease_to(s.z, wide, 12.0), 0.0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let squint = f_param(2u);
    let shock = f_param(4u);
    var o = vec4<f32>(0.0);
    for (var i = 0u; i < 5u; i++) {
        let s = slot(i);
        let staring = clamp(length(s.xy), 0.0, 1.0);
        let shake = s.z * shock * vec2<f32>(sin(state.time * 47.0), sin(state.time * 39.0)) * 0.05;
        let t = fract(state.time / 5.3 + 0.37 * f32(EHEAD[i]));
        let blink = 1.0 - smoothstep(0.010, 0.026, abs(t - 0.5));
        let shut = squint * mix(0.25, 0.62, staring) * (1.0 - s.z);
        let e = puppet_eye(p, i, s.xy + shake, shut, s.z * shock, f_param(3u));
        o = e + o * (1.0 - e.a);
        let l = lid(p, i, blink * (1.0 - s.z), f_param(3u));
        o = l + o * (1.0 - l.a);
    }
    let base = fx_in(uv);
    let held = surface_trio(vec3<f32>(1.0), uv, 6u).x;
    let col = mix(base.rgb, o.rgb + base.rgb * (1.0 - o.a), held) * f_param(5u);
    return vec4<f32>(max(col, vec3<f32>(0.0)), max(base.a, o.a * held)) * mask;
}
