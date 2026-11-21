// #import sdf — signed distances to shapes (negative inside, positive outside, in the
// units of `p`), ways to combine them, and anti-aliased ink from a distance.
// Work in `aspect_uv` space (`#import space`) so shapes keep their proportions; then
// one pixel is `pixel()` and the `aa_*` functions take it as `px`.

fn sd_circle(p: vec2<f32>, r: f32) -> f32 {
    return length(p) - r;
}

// A box centred on the origin with half-size `b`.
fn sd_box(p: vec2<f32>, b: vec2<f32>) -> f32 {
    let d = abs(p) - b;
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0);
}

// The same with corners of radius `r` (the box keeps its outer size).
fn sd_round_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    return sd_box(p, b - vec2<f32>(r)) - r;
}

// Distance to the segment a–b (never negative: subtract a radius for a capsule).
fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a; let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
    return length(pa - ba * h);
}

// A regular hexagon, flat top, `r` = centre to the middle of a side.
fn sd_hexagon(p0: vec2<f32>, r: f32) -> f32 {
    let k = vec3<f32>(-0.866025404, 0.5, 0.577350269);
    var p = abs(p0);
    p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
    p -= vec2<f32>(clamp(p.x, -k.z * r, k.z * r), r);
    return length(p) * sign(p.y);
}

// An equilateral triangle pointing up the canvas, `r` = half a side.
fn sd_triangle(p0: vec2<f32>, r: f32) -> f32 {
    let k = 1.7320508;
    var p = vec2<f32>(abs(p0.x) - r, r / k - p0.y);
    if (p.x + k * p.y > 0.0) {
        p = vec2<f32>(p.x - k * p.y, -k * p.x - p.y) / 2.0;
    }
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}

// Union with a blend of width `k` (the two shapes melt into each other); `k` = 0 is
// `min`.
fn op_smooth_union(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / max(k, 1e-6);
    return min(a, b) - h * h * k * 0.25;
}

// Intersection with the same blend.
fn op_smooth_intersect(a: f32, b: f32, k: f32) -> f32 {
    return -op_smooth_union(-a, -b, k);
}

// The shape's outline as a shape of its own, `w` thick.
fn op_ring(d: f32, w: f32) -> f32 {
    return abs(d) - 0.5 * w;
}

// `p` folded into one cell of an endless grid of `period`: one shape, drawn everywhere.
fn op_repeat(p: vec2<f32>, period: vec2<f32>) -> vec2<f32> {
    return p - period * round(p / period);
}

// Coverage of the inside of a shape at distance `d`, with a one-pixel edge:
// 1 inside, 0 outside, no stair-steps. `px` is one pixel in `d`'s units.
fn aa_fill(d: f32, px: f32) -> f32 {
    return clamp(0.5 - d / max(px, 1e-9), 0.0, 1.0);
}

// Coverage of a line `w` wide along the shape's edge. Below one pixel wide it
// dims instead of breaking up, so a hairline stays continuous.
fn aa_stroke(d: f32, w: f32, px: f32) -> f32 {
    let half = 0.5 * max(w, px);
    return clamp(0.5 + (half - abs(d)) / max(px, 1e-9), 0.0, 1.0) * min(w / max(px, 1e-9), 1.0);
}

// The same two with the pixel size taken from the screen derivatives of `d`: for a
// distance in a warped space where no single `px` holds. Call outside branches.
fn aa_fill_auto(d: f32) -> f32 {
    return aa_fill(d, fwidth(d));
}

fn aa_stroke_auto(d: f32, w: f32) -> f32 {
    return aa_stroke(d, w, fwidth(d));
}

// Light falling off outside a shape: 1 at the edge and inside, 1/e at `radius` away.
fn sd_glow(d: f32, radius: f32) -> f32 {
    return exp(-max(d, 0.0) / max(radius, 1e-6));
}
