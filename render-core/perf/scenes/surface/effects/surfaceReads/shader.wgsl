// Bench `surface-reads`: eight reads of the wall per pixel, a mix of sharp and
// blurred, so the scenario prices what an effect conditioned on the surface pays.
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let lit = surface_lit(uv, 0.0);
    let dark = surface_dark(uv, 0.01);
    let alb = surface_albedo(uv, 0.004);
    let d = surface_depth(uv, 0.0);
    let flow = surface_flow(uv, 0.02);
    let line = conditioning(MAP_LINEART_XDOG, uv, 0.0).r;
    let n = surface_normal(uv, 0.003);
    let sd = region_sdf(uv);
    let t = state.time;
    let wave = 0.5 + 0.5 * sin(t * 2.0 + d * 12.0 + dot(flow.xy, uv) * 40.0);
    let c = (lit * 0.3 + dark * 0.2) * alb * wave + vec3<f32>(line * flow.z, n.z * 0.1, smoothstep(0.0, 0.02, sd) * 0.1);
    let a = f_param(0u) * mask;
    return vec4<f32>(c * a, a);
}
