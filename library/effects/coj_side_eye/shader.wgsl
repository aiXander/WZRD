#import maps
#import hash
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
    let lids = f_param(2u);
    let shock = f_param(4u);
    let iris = c_param(0u).rgb * c_param(0u).rgb;
    let metal = c_param(1u).rgb * c_param(1u).rgb;
    var o = vec4<f32>(0.0);
    for (var i = 0u; i < 5u; i++) {
        let e = EYES[i];
        let q = p - e.xy;
        if (dot(q, q) > e.z * e.z * 9.0) { continue; }
        let s = slot(i);
        let R = e.z * f_param(3u) * (1.0 + 0.16 * s.z * shock);
        let n = q / R;
        let r = length(n);
        // the socket: a cast metal ring round a dark gap
        o = over(o, vec3<f32>(0.0), 0.7 * (1.0 - smoothstep(1.0, 1.42, length(n - vec2<f32>(0.05, 0.10)))));
        let ring = (r - 1.09) / 0.11;
        let rl = dot(normalize(q + vec2<f32>(1e-3, 0.0)) * ring, vec2<f32>(-0.5, -0.8));
        o = over(o, metal * (0.25 + 0.8 * smoothstep(-0.6, 0.9, rl)) + vec3<f32>(1.0, 0.95, 0.85) * pow(clamp(0.5 + 0.6 * rl, 0.0, 1.0), 9.0), cov((abs(ring) - 1.0) * 0.11 * R));
        // glass ball: iris painted on a sphere, so it foreshortens as it turns
        let z = sqrt(max(1.0 - r * r, 0.0));
        let shake = s.z * shock * vec2<f32>(sin(state.time * 47.0), sin(state.time * 39.0)) * 0.035;
        let g = clamp(s.xy * 0.66 + shake, vec2<f32>(-0.7), vec2<f32>(0.7));
        let ax = vec3<f32>(g, sqrt(max(1.0 - dot(g, g), 0.0)));
        let v = vec3<f32>(n, z);
        let c = dot(v, ax);
        let ang = acos(clamp(c, -1.0, 1.0));
        let flat = v.xy - ax.xy * c;
        let th = atan2(flat.y, flat.x);
        let ri = mix(0.66, 0.42, s.z * min(shock, 1.0));
        let fib = vnoise(vec2<f32>(th * 9.0 + 40.0, ang * 5.0)) * 0.6 + vnoise(vec2<f32>(th * 22.0 + 90.0, ang * 9.0)) * 0.4;
        let rad = ang / ri;
        let vein = pow(1.0 - abs(2.0 * vnoise(vec2<f32>(th * 4.0 + 20.0 + 1.5 * vnoise(n * 6.0), ang * 2.0)) - 1.0), 12.0) * smoothstep(1.2, 2.2, rad);
        var col = mix(vec3<f32>(0.93, 0.90, 0.84), vec3<f32>(0.75, 0.06, 0.04), vein * 0.55);
        var ir = iris * (0.25 + 1.5 * fib * fib) * mix(1.5, 0.7, rad) + vec3<f32>(0.9, 0.5, 0.1) * exp(-pow((rad - 0.52) * 7.0, 2.0)) * fib;
        ir *= 1.0 - 0.9 * smoothstep(0.78, 1.0, rad);
        ir *= 0.55 + 0.9 * smoothstep(-0.5, 0.6, dot(flat, vec2<f32>(0.4, 0.8)) / ri);
        col = mix(ir, col, smoothstep(0.96, 1.05, rad));
        col = mix(vec3<f32>(0.004), col, smoothstep(0.42, 0.48, rad));
        col *= 0.30 + 0.75 * pow(z, 0.45);
        let lidy = (-1.0 + 1.22 * lids * (1.0 - s.z) + 0.22 * n.x * n.x) ;
        col *= 0.35 + 0.65 * smoothstep(0.0, 0.34, n.y - lidy);
        // the light of a window, and a softer one from the floor
        let w1 = n - vec2<f32>(-0.34, -0.36);
        col += vec3<f32>(1.0) * falls(0.17, 0.12, max(abs(w1.x + w1.y * 0.25), abs(w1.y) * 1.1)) * smoothstep(0.012, 0.03, abs(w1.x)) * smoothstep(0.012, 0.03, abs(w1.y)) * 1.2;
        col += vec3<f32>(0.5, 0.65, 0.9) * 0.45 * smoothstep(0.72, 0.9, r) * smoothstep(0.2, 0.9, n.y + n.x * 0.4);
        o = over(o, col, cov((r - 1.0) * R));
        // hammered metal lids
        let lt = n.y - lidy;
        let lo = (1.0 - 0.42 * lids * (1.0 - s.z) - 0.16 * n.x * n.x) - n.y;
        let on = max(cov(lt * R), cov(lo * R)) * cov((r - 1.0) * R) * min(lids * 20.0, 1.0);
        let ham = vnoise(n * 7.0 + f32(i) * 5.0) - 0.5;
        let ll = 0.45 * z + dot(n, vec2<f32>(-0.35, -0.55)) + ham * 0.5;
        let lip = exp(-pow((min(abs(lt), abs(lo)) - 0.05) * 22.0, 2.0));
        o = over(o, metal * (0.18 + 0.95 * smoothstep(-0.3, 0.9, ll)) + vec3<f32>(1.0, 0.95, 0.85) * (pow(clamp(ll, 0.0, 1.0), 7.0) * 1.5 + 0.5 * lip * step(n.y, 0.0)), on);
    }
    // real coverage in alpha: black parts hide what plays underneath (row blend "alpha")
    let held = surface_trio(vec3<f32>(1.0), uv, 6u).x * mask;
    return vec4<f32>(max(o.rgb * f_param(5u), vec3<f32>(0.0)), clamp(o.a, 0.0, 1.0)) * held;
}
