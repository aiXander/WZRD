#import maps
#import space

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

fn bounce(x: f32) -> f32 {                            // falls, lands, hops twice
    if (x < 0.55) { return x * x / 0.3025; }
    if (x < 0.82) { let k = (x - 0.685) / 0.135; return 1.0 - 0.16 * (1.0 - k * k); }
    let k = (x - 0.91) / 0.09;
    return 1.0 - 0.05 * max(1.0 - k * k, 0.0);
}
fn lens(q: vec2<f32>, R: f32, style: u32) -> f32 {
    if (style == 0u) {                                // wayfarer: wide top, narrow bottom
        let w = R * (1.06 - 0.20 * smoothstep(-0.8, 0.9, q.y / R));
        let b = abs(q) - vec2<f32>(w, R * 0.80) + R * 0.28;
        return length(max(b, vec2<f32>(0.0))) + min(max(b.x, b.y), 0.0) - R * 0.28;
    }
    if (style == 1u) { return length(q) - R * 0.98; }
    if (style == 2u) {                                // pixels: a stepped block
        let c = (floor(q / 6.0) + 0.5) * 6.0;
        let cut = select(0.0, 6.0, c.y > R * 0.15) + select(0.0, 6.0, c.y > R * 0.50);
        return max(abs(c.x) - R * 1.08 + cut, max(-c.y - R * 0.62, c.y - R * 0.70)) - 1.0;
    }
    let a = atan2(q.x, -q.y);                         // a star
    let f = abs(fract(a / 6.28318 * 5.0 + 0.5) - 0.5) * 2.0;
    return (length(q) - R * mix(1.38, 0.76, f)) * 0.7;
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let h = head_of(p);
    let style = u32(f_param(2u) + 0.5);
    let ctr = array<vec2<f32>, 3>(vec2<f32>(302.0, 282.0), vec2<f32>(676.0, 319.0), vec2<f32>(1049.0, 264.5))[h];
    let gap = array<f32, 3>(0.0, 40.0, 25.0)[h];
    let R = array<f32, 3>(38.0, 34.0, 23.5)[h] * f_param(3u);
    let d = clamp(f_param(0u) * 1.5 - 0.25 * f32(h), 0.0, 1.0);
    let b = bounce(d);
    let peek = f_param(1u);
    let fallen = array<f32, 3>(128.0, 150.0, 170.0)[h];
    let tilt = (1.0 - b) * array<f32, 3>(0.5, -0.4, 0.6)[h] + peek * array<f32, 3>(0.10, -0.08, 0.12)[h];
    var q = rot2(p - ctr - vec2<f32>(0.0, -(1.0 - b) * fallen + peek * R * 1.05), tilt);
    if (style == 2u) { q = (floor(q / 6.0) + 0.5) * 6.0; }
    let left = gap > 0.0 && q.x < 0.0;
    let l = vec2<f32>(q.x - select(gap, -gap, left), q.y);
    let ln = lens(l, R, style);

    let metal = c_param(0u).rgb * c_param(0u).rgb;
    let tint = c_param(1u).rgb * c_param(1u).rgb;
    let rimw = select(R * 0.15, 5.0, style == 2u);
    let barh = select(R * 0.09, 5.0, style == 2u);
    let arm = max(abs(q.y + R * 0.34) - barh, -(abs(q.x) - gap - R * 0.8));
    let bridge = max(abs(q.y + R * 0.30) - barh, abs(q.x) - gap);
    let fr = min(ln - rimw, min(arm, select(1e5, bridge, gap > 0.0)));
    var o = vec4<f32>(0.0);
    if (d > 0.0) {
        // it sits in front of the face: a soft shadow falls below it
        let s2 = vec2<f32>(l.x - R * 0.05, l.y - R * 0.20);
        let shd = min(lens(s2, R, style) - rimw, max(abs(q.y + R * 0.16) - barh, -(abs(q.x) - gap - R * 0.8)));
        o = over(o, vec3<f32>(0.0), 0.62 * (1.0 - smoothstep(-2.0, R * 0.22, shd)));
        // glass: a bulging mirror
        let n = l / R;
        let r2 = min(dot(n, n), 1.6);
        let v = n * (0.72 + 0.42 * r2);
        let horizon = v.y + 0.05 * sin(v.x * 4.0 + 1.0);
        var g = mix(tint * 0.10, tint * 0.95, smoothstep(-1.2, 0.05, horizon));
        g = mix(g, vec3<f32>(1.0, 0.50, 0.16), 0.85 * exp(-pow((horizon - 0.02) * 6.0, 2.0)));
        g = mix(g, vec3<f32>(0.05, 0.015, 0.05), smoothstep(0.02, 0.12, horizon));
        // a party behind you: strings of warm bulbs, bent with the glass
        for (var b = 0; b < 2; b++) {
            let row = v.y - 0.32 - 0.34 * f32(b) - 0.10 * cos(v.x * 2.2 + f32(b));
            let cell = v.x * (4.5 - f32(b)) + state.time * 0.12;
            let id = floor(cell);
            let bl = vec2<f32>((fract(cell) - 0.5) / (4.5 - f32(b)), row);
            let hue = 0.5 + 0.5 * cos(vec3<f32>(0.0, 2.1, 4.2) + id * 1.9 + f32(b));
            g += (hue * hue + vec3<f32>(0.25, 0.12, 0.02)) * (exp(-dot(bl, bl) * 420.0) * 1.6 + exp(-dot(bl, bl) * 60.0) * 0.35) * (0.75 + 0.25 * sin(state.time * 2.0 + id * 2.7));
        }
        g *= 1.0 - 0.55 * smoothstep(0.5, 1.15, r2);
        let gl = (l.x + l.y * 0.7) / R;
        g += vec3<f32>(1.0) * 0.55 * falls(0.13, 0.05, abs(gl + 0.72)) * falls(0.35, -0.4, n.y);
        let sweep = fract(state.time * 0.16 - 0.1 * f32(h)) * 14.0 - 2.0;
        g += vec3<f32>(1.0, 0.95, 0.85) * f_param(4u) * 0.8 * exp(-pow((gl - sweep) * 5.0, 2.0));
        o = over(o, g, cov(ln));
        // rim: a round metal wire, lit from above left
        let across = select(clamp(ln / rimw * 2.0 - 1.0, -1.0, 1.0), clamp((q.y + R * 0.32) / barh, -1.0, 1.0), ln > rimw);
        let dirn = normalize(l + vec2<f32>(0.001, 0.0));
        let nrm = select(dirn * across, vec2<f32>(0.0, across), ln > rimw);
        let lit = dot(nrm, vec2<f32>(-0.5, -0.8));
        let env = 0.16 + 0.75 * smoothstep(-0.7, 0.9, lit) + 0.35 * sin(atan2(dirn.y, dirn.x) * 3.0 + state.time * 0.4) * (1.0 - across * across);
        let hot = pow(clamp(0.5 + 0.62 * lit, 0.0, 1.0), 9.0) + 0.5 * exp(-pow((gl - sweep) * 4.0, 2.0)) * f_param(4u);
        o = over(o, metal * max(env, 0.05) + vec3<f32>(1.0, 0.95, 0.85) * hot, cov(max(fr, -ln)));
    }
    // real coverage in alpha: black parts hide what plays underneath (row blend "alpha")
    let held = surface_trio(vec3<f32>(1.0), uv, 6u).x * mask;
    return vec4<f32>(max(o.rgb * f_param(5u), vec3<f32>(0.0)), clamp(o.a, 0.0, 1.0)) * held;
}
