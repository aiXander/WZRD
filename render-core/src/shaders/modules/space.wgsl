// #import space — coordinate frames. Canvas uv is 0..1 on both axes, so on a 16:9
// canvas a circle drawn in uv is an ellipse on the wall.

// Canvas uv with x stretched so both axes measure canvas heights: shapes keep
// their proportions. One pixel is `pixel()` in this space.
fn aspect_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x * state.resolution.x / max(state.resolution.y, 1.0), uv.y);
}

// One output pixel in canvas heights: the unit `aspect_uv` and the `blur` arguments
// share.
fn pixel() -> f32 {
    return 1.0 / max(state.resolution.y, 1.0);
}

// 0..1 across the pass's own region box (stretched to it).
fn region_uv(uv: vec2<f32>) -> vec2<f32> {
    let b = region_bbox();
    return (uv - b.xy) / max(b.zw - b.xy, vec2<f32>(1e-4));
}

// `q` turned by `a` radians.
fn rot2(q: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a); let s = sin(a);
    return vec2<f32>(q.x * c - q.y * s, q.x * s + q.y * c);
}

// Polar coordinates around `centre`: (radius, angle in turns 0..1).
fn polar(p: vec2<f32>, centre: vec2<f32>) -> vec2<f32> {
    let d = p - centre;
    return vec2<f32>(length(d), atan2(d.y, d.x) / 6.2831853 + 0.5);
}
