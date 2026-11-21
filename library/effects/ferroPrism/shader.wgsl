// ferroPrism — a generator: ferrofluid seen through a prism. A dark presence (a head
// and shoulders) sits at the centre; liquid chrome drops march out from it along
// mirrored spokes, and every edge splits into a spectrum, red and yellow on one side,
// blue on the other. The picture is one height field read three times, a little
// further out for red and a little further in for blue, so the split is real
// dispersion: it widens with distance and flares when a kick passes.
// Audio: `kick` (a ring leaves the presence on the low-band onset, pushes the drops
// outward and widens the split; 0 = none).
// Dials (float order): 0 spokes, 1 flow (integrated), 2 melt, 3 prism, 4 body, 5 kick,
// 6 hue, 7 frame, 8 gain, 9-11 the surface-map trio.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}
// Seven wavelengths, red to violet; each channel sums to 1, so an unsplit edge is white.
const SPECTRUM = array<vec3<f32>, 7>(
    vec3<f32>(0.294, 0.0, 0.0), vec3<f32>(0.294, 0.134, 0.0), vec3<f32>(0.265, 0.269, 0.0),
    vec3<f32>(0.0, 0.299, 0.051), vec3<f32>(0.0, 0.239, 0.305), vec3<f32>(0.015, 0.06, 0.339),
    vec3<f32>(0.132, 0.0, 0.305));
fn turb(p0: vec2<f32>, t: f32) -> vec2<f32> {
    var p = p0; var f = 2.0;
    var r = mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
    for (var i = 0; i < 4; i = i + 1) {
        let phase = f * (r * p).y + t + f32(i);
        p += 0.7 * vec2<f32>(r[0][0], r[1][0]) * sin(phase) / f;
        r = r * mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
        f *= 1.4;
    }
    return p;
}
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}
// The presence: a head over rounded shoulders, in units of the body scale.
fn body_sd(p: vec2<f32>) -> f32 {
    let head = length(p - vec2<f32>(0.0, -0.64)) - 0.34;
    let torso = (length((p - vec2<f32>(0.0, 0.36)) / vec2<f32>(0.92, 0.62)) - 1.0) * 0.62;
    return smin(head, torso, 0.16);
}
// The liquid: spokes round the presence (mirrored left to right), drops marching out
// along each spoke. x = height 0..1, y = distance from the body.
fn lobes(p0: vec2<f32>, t: f32, n: f32, k: f32, melt: f32, bs: f32, push: f32) -> vec2<f32> {
    let pm = vec2<f32>(abs(p0.x), p0.y);
    let w0 = pm * 2.2;
    let w = pm + (turb(w0, t * 0.35) - w0) * melt * 0.2;
    let sd = body_sd(w / bs) * bs;
    let th = atan2(abs(w.x) + 1e-4, -w.y) / PI;
    let sp = th * n;
    let i = floor(sp); let f = sp - i;
    let h = hash22(vec2<f32>(i, 91.0));
    let u = pow(max(sd, 0.0) + 0.02, 0.7) * k * (0.75 + 0.5 * h.y) * (1.0 + 0.1 * sin(t * 0.09 + h.x * 2.0))
          - t * 0.25 * (0.6 + 0.8 * h.x) + h.y * 7.0 - push;
    let fu = fract(u);
    // A drop: a slow swell to a round head on the outside, a thin tail behind it.
    let size = 0.72 + 0.56 * hash22(vec2<f32>(i, floor(u) + 300.0)).x;
    let drop = fu * sqrt(fu) * (1.0 - smoothstep(0.8, 1.0, fu)) * 1.25 * size;
    // The thread that fuses a spoke's drops: a slow tide along the spoke, thinning outward.
    let thread = 0.3 + 0.085 * melt + 0.06 * sin(u * 0.35 - t * 0.13 + 1.0) - 0.05 * min(length(pm), 1.2);
    let a = sin(PI * f);
    return vec2<f32>(a * sqrt(a) * max(drop, thread), sd);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let spokes = f_param(0u);
    let melt = f_param(2u);
    let prism = f_param(3u);
    let body = f_param(4u);
    let kick = f_param(5u);
    let hue = f_param(6u);
    let gain = f_param(8u);
    let sm_amt = clamp(f_param(11u), 0.0, 1.0);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var ctr = vec2<f32>(0.5); var hs = 1.0;
    if (f_param(7u) > 0.5) {
        let bb = region_bbox();
        ctr = region_centroid(); hs = clamp(bb.w - bb.y, 0.25, 1.0);
    }
    let p = (uv - ctr) * vec2<f32>(aspect, 1.0) / hs;
    let t = i_param(1u) % 4096.0;
    let bs = 0.02 + body * 0.2;
    let r = length(p);
    let dir = p / max(r, 1e-4);
    let front = r - state.beat_phase * 0.9;
    // A narrow front: the kick travels as a ring. A wide one lit a tenth of the wall at once and read as a flash.
    let ring = exp(-front * front * 160.0) * state.onset_low * kick;
    let push = ring * 0.18 + state.audio_low * kick * 0.1;
    let n = floor(spokes + 0.5);
    let beads = 5.0 * pow(n / 14.0, 0.8);
    let disp = (0.003 + 0.02 * prism) * (0.4 + r) * clamp(14.0 / n, 0.4, 1.6) * (1.0 + ring * 0.7);

    let g = lobes(p, t, n, beads, melt, bs, push);
    let fw = max(fwidth(g.x), 1e-4);
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let hr = lobes(p - dir * disp, t, n, beads, melt, bs, push).x;
    let hb = lobes(p + dir * disp, t, n, beads, melt, bs, push).x;
    let thr = 0.36;
    // The split: along the radial offset the height is a parabola through the three
    // taps, read at seven wavelengths, so an edge spreads into a continuous spectrum.
    // The band is capped in height, so a wide split never floods a drop's body.
    let h1 = (hb - hr) * 0.5;
    let h2 = (hb + hr) * 0.5 - g.x;
    let band = min(1.0, 0.16 / max(abs(h1), 1e-4));
    // Each wavelength's edge is as soft as the gap to the next, so the seven blend.
    let wd = max(fw, abs(h1) * band * 0.3);
    var col = vec3<f32>(0.0);
    for (var i = 0; i < 7; i = i + 1) {
        let l = (f32(i) - 3.0) / 3.0 * band;
        let h = g.x + l * h1 + l * l * h2;
        let s = max(h - thr, 0.0) / (1.0 - thr);
        // Dark liquid glass: the light sits in the rim.
        col += SPECTRUM[i] * (smoothstep(-wd, wd, h - thr) * (exp(-s * 15.0) * 1.35 + 0.008));
    }
    // The overlapping wavelengths wash each other out: push the fringe back to full colour.
    let lum = dot(col, vec3<f32>(0.3, 0.6, 0.1));
    col = max(vec3<f32>(lum) + (col - vec3<f32>(lum)) * 1.7, vec3<f32>(0.0));
    // One highlight: a soft crescent inside the outer end of the drop.
    let sg = max(g.x - thr, 0.0) / (1.0 - thr);
    let kq = (sg - 0.34) / 0.15;
    col += vec3<f32>(0.5 * smoothstep(0.0, 0.9, -h1 / disp * 0.1) * exp(-kq * kq) * smoothstep(-1.0, 1.0, (g.x - thr) / fw));
    col = mix(vec3<f32>(dot(col, vec3<f32>(0.3, 0.6, 0.1))), col, smoothstep(0.0, 0.15, prism));
    col = col * mix(vec3<f32>(1.0), oklch(0.85, 0.07, hue) * 1.4, 0.5);
    let aura = min(g.x / thr, 1.0);
    col += oklch(0.45, 0.13, hue) * aura * aura * 0.22 * (1.0 - 0.7 * smoothstep(-1.0, 1.0, (g.x - thr) / fw));
    col *= smoothstep(0.0, 0.03, g.y) * (1.0 + ring * 0.8);
    col = vec3<f32>(1.0) - exp(-col * 1.3);
    if (sm_amt > 0.0) {
        let f = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        if (u32(f_param(10u) + 0.5) == 0u) { col *= mix(1.0, f, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, f); }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
