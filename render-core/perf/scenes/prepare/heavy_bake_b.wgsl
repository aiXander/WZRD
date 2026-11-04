// A deliberately heavy bake (shader-memory P2 bench): a long serial loop per pixel,
// 1900 iterations: the probe prices it ≈ 200 ms over 1376×768 on the M2 (a clocked-up GPU); at
// an idle 60 Hz clock it runs 3-5× that, spread over one tile a frame. Body b differs by a constant,
// so each load is a new bake.
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    var a = uv.x * 3.1 + uv.y + 2.0;
    for (var i = 0; i < 1900; i++) {
        a = fract(sin(a * 12.9898 + f32(i) * 0.37) * 43758.5453);
    }
    return vec4<f32>(a, uv, 1.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    return sample_prepared(uv, 0.0) * 0.05 * mask;
}
