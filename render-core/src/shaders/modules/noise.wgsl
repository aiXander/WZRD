// #import noise — coherent noise on the `hash` module's integer hashes.
// One unit of `p` is one noise cell: scale `p` to set the feature size.
#import hash

// Value noise, 0..1, smooth (C1).
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
}

// Value noise in 3D, 0..1: `p.z` as time gives a field that boils in place.
fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec3<u32>(vec3<i32>(i) + vec3<i32>(1048576));
    let a = mix(mix(h1(c.x, c.y, c.z), h1(c.x + 1u, c.y, c.z), u.x),
                mix(h1(c.x, c.y + 1u, c.z), h1(c.x + 1u, c.y + 1u, c.z), u.x), u.y);
    let b = mix(mix(h1(c.x, c.y, c.z + 1u), h1(c.x + 1u, c.y, c.z + 1u), u.x),
                mix(h1(c.x, c.y + 1u, c.z + 1u), h1(c.x + 1u, c.y + 1u, c.z + 1u), u.x), u.y);
    return mix(a, b, u.z);
}

fn _noise_grad(cell: vec2<f32>) -> vec2<f32> {
    return hash22(cell) * 2.0 - 1.0;
}

// Simplex noise, about -1..1, zero mean: rounder and less grid-aligned than value
// noise, three corners a sample instead of four.
fn snoise(p: vec2<f32>) -> f32 {
    let i = floor(p + (p.x + p.y) * 0.366025404);
    let a = p - i + (i.x + i.y) * 0.211324865;
    let o = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a.x > a.y);
    let b = a - o + 0.211324865;
    let c = a - 1.0 + 0.42264973;
    let h = max(vec3<f32>(0.5) - vec3<f32>(dot(a, a), dot(b, b), dot(c, c)), vec3<f32>(0.0));
    let n = h * h * h * h * vec3<f32>(dot(a, _noise_grad(i)), dot(b, _noise_grad(i + o)), dot(c, _noise_grad(i + 1.0)));
    return dot(n, vec3<f32>(70.0));
}

// Fractal value noise, 0..1: `octaves` layers, each twice as fine and half as strong,
// turned so the grid never lines up. 5 octaves is the usual cloud.
fn fbm(p0: vec2<f32>, octaves: i32) -> f32 {
    var p = p0;
    var amp = 0.5;
    var sum = 0.0;
    var norm = 0.0;
    for (var i = 0; i < octaves; i++) {
        sum += amp * vnoise(p);
        norm += amp;
        p = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * p + vec2<f32>(17.3, 5.1);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-4);
}

// A divergence-free flow field from simplex noise (the curl of a scalar potential):
// things advected along it swirl and never pile up or thin out. Four `snoise` calls.
fn curl_noise(p: vec2<f32>) -> vec2<f32> {
    let e = 0.01;
    let dx = snoise(p + vec2<f32>(e, 0.0)) - snoise(p - vec2<f32>(e, 0.0));
    let dy = snoise(p + vec2<f32>(0.0, e)) - snoise(p - vec2<f32>(0.0, e));
    return vec2<f32>(dy, -dx) / (2.0 * e);
}

// Cellular (Worley) noise: (distance to the nearest feature point, to the second
// nearest), in cells. `y - x` is 0 on the cell walls: cracks, scales, foam.
fn worley(p: vec2<f32>) -> vec2<f32> {
    let i = floor(p); let f = p - i;
    var d = vec2<f32>(8.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let g = vec2<f32>(f32(x), f32(y));
            let r = g + hash22(i + g) - f;
            let q = dot(r, r);
            if (q < d.x) {
                d = vec2<f32>(q, d.x);
            } else if (q < d.y) {
                d.y = q;
            }
        }
    }
    return sqrt(d);
}
