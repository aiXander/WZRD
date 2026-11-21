// #import hash — integer hashes (PCG): the same value on every GPU, no banding, no
// repeats at large coordinates (which `fract(sin(x) * 43758.5)` has).
// Every float result is uniform in [0, 1).

// One u32 → one u32.
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

// A whole-number cell → two values. `cell` must already be floored (a negative
// fraction truncates toward zero otherwise).
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}

// Three integers (a cell, a row, a step, a salt…) → three values / one value.
fn h3(a: u32, b: u32, c: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(a, b, c))) * 2.3283064e-10;
}

fn h1(a: u32, b: u32, c: u32) -> f32 {
    return f32(pcg3d(vec3<u32>(a, b, c)).x) * 2.3283064e-10;
}

// A float coordinate's cell as a u32 that stays positive for any on-canvas value:
// the argument `h3` / `h1` want.
fn cell_u(v: f32) -> u32 {
    return u32(i32(floor(v)) + 1048576);
}
