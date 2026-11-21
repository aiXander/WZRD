// #import light — the last lines of an effect: taming overdrive, dithering dark
// gradients, and packing premultiplied additive RGBA (alpha = the brightest channel,
// so a stage downstream sees where the light is).

// Unbounded light → 0..1 without a hard clip: linear near 0, rolling off toward 1.
fn soft_clip(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) - exp(-c); }

// Identity up to 0.75, then a soft roll toward 1: a clip stays bit-true, only what
// was added on top of it bends.
fn knee(c: vec3<f32>) -> vec3<f32> {
    let over = max(c - vec3<f32>(0.75), vec3<f32>(0.0));
    return min(c, vec3<f32>(0.75)) + 0.25 * (vec3<f32>(1.0) - exp(-over * 4.0));
}

// Colour × mask as the pass's output.
fn out(col: vec3<f32>, mask: f32) -> vec4<f32> {
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}

// A generator's output: soft-clipped (a 1.5 shoulder), masked, times its gain dial.
fn finish(c: vec3<f32>, mask: f32, gain: f32) -> vec4<f32> {
    let col = max((vec3<f32>(1.0) - exp(-c * 1.5)) * mask * gain, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}

// A clip effect's output: no tone curve (the clip's own values pass), masked, gained.
fn finish_clip(c: vec3<f32>, mask: f32, gain: f32) -> vec4<f32> {
    let col = max(c * mask * gain, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}

// About one 8-bit step of triangular noise, scaled to the colour's own level and
// re-rolled every frame: breaks the bands a slow dark gradient shows on a projector.
// Black stays black. For a pattern without clumps use the prelude's `blue_noise`.
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// An 8×8 ordered-dither threshold in (0, 1) for an integer pixel: the visible,
// crisp crosshatch (a look), where `dither` is the invisible kind.
fn bayer8(c: vec2<u32>) -> f32 {
    let v = 16u * _bayer2(c.x, c.y) + 4u * _bayer2(c.x >> 1u, c.y >> 1u) + _bayer2(c.x >> 2u, c.y >> 2u);
    return (f32(v) + 0.5) / 64.0;
}

fn _bayer2(x: u32, y: u32) -> u32 {
    return ((x ^ y) & 1u) * 2u + (y & 1u);
}
