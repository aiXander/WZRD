#import maps
// flat_color: one even colour over the target. For testing regions, alignment and brightness.
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let c = c_param(0u).rgb;
    let col = surface_trio(c * c * f_param(0u), uv, 1u);   // c * c: the picked hex comes out as picked
    let o = max(col, vec3<f32>(0.0)) * mask;
    return vec4<f32>(o, max(o.r, max(o.g, o.b)));
}