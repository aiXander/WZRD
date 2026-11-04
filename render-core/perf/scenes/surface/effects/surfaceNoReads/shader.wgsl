// Control for `surface-reads`: its arithmetic with every read replaced by uv math.
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let lit = vec3<f32>(uv, 0.5);
    let dark = vec3<f32>(uv.yx, 0.4);
    let alb = vec3<f32>(0.8);
    let d = uv.y;
    let flow = vec4<f32>(0.7, 0.7, uv.x, uv.y);
    let line = fract(uv.x * 9.0);
    let n = normalize(vec3<f32>(uv - 0.5, 1.0));
    let sd = 0.5 - abs(uv.x - 0.5);
    let t = state.time;
    let wave = 0.5 + 0.5 * sin(t * 2.0 + d * 12.0 + dot(flow.xy, uv) * 40.0);
    let c = (lit * 0.3 + dark * 0.2) * alb * wave + vec3<f32>(line * flow.z, n.z * 0.1, smoothstep(0.0, 0.02, sd) * 0.1);
    let a = f_param(0u) * mask;
    return vec4<f32>(c * a, a);
}
