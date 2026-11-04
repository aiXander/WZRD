// edgeGlow — the clip's outlines, lit; the flat areas go dark.
// Library clip effect (gig F1, Resolume's Edge Detection). Audio: drive `boost`.
//
// Sobel on gamma-encoded luma over a 3×3 ring `width` output pixels wide.
// Edges take the clip's own colour (normalised so dark edges still glow),
// blended toward `tint` by `colorize`; `fill` lets a little of the plain
// clip show underneath.
// Surface (f_param 5–7, the map trio): Mask by the picked map; Trace lights the
// map's own lines wherever the clip is lit, so a figure passing over the wall draws
// the architecture's outline in its colour; Reveal a threshold the fader rides.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

fn luma(c: vec4<f32>) -> f32 {
    return sqrt(max(dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
}

// ── The surface-map trio: f_param 5 map (catalog index), 6 mode, 7 amount ──
const M_MASK: u32 = 0u;
const M_TRACE: u32 = 1u;
const M_REVEAL: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(5u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let width = max(f_param(0u), 0.25);
    let boost = f_param(1u);
    let fill = f_param(2u);
    let colorize = clamp(f_param(3u), 0.0, 1.0);
    let gain = f_param(4u);
    let tint = c_param(0u);

    let px = width / max(state.resolution.xy, vec2<f32>(1.0));
    let c = fx_in(uv);
    let tl = luma(fx_in(uv + vec2<f32>(-px.x, -px.y)));
    let tc = luma(fx_in(uv + vec2<f32>(0.0, -px.y)));
    let tr = luma(fx_in(uv + vec2<f32>(px.x, -px.y)));
    let ml = luma(fx_in(uv + vec2<f32>(-px.x, 0.0)));
    let mr = luma(fx_in(uv + vec2<f32>(px.x, 0.0)));
    let bl = luma(fx_in(uv + vec2<f32>(-px.x, px.y)));
    let bc = luma(fx_in(uv + vec2<f32>(0.0, px.y)));
    let br = luma(fx_in(uv + vec2<f32>(px.x, px.y)));
    let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
    let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
    var edge = clamp(length(vec2<f32>(gx, gy)) * boost, 0.0, 1.0);
    // The map: one read, none at amount 0.
    let sm_mode = u32(f_param(6u) + 0.5);
    let sm_amt = clamp(f_param(7u), 0.0, 1.0);
    var sm_k = 1.0;
    var wall_e = 0.0;
    var wall_rgb = vec3<f32>(0.0);
    if (sm_amt > 0.0) {
        let f = sm_field(uv, 0.0);
        if (sm_mode == M_TRACE) {
            // The wall's line lights where the clip's light lies on it or near it: six
            // clip taps on a 32 px ring sense the light around, and lend its colour.
            let rr = 32.0 / max(state.resolution.xy, vec2<f32>(1.0));
            var near = vec3<f32>(0.0);
            for (var i = 0; i < 6; i = i + 1) {
                let an = f32(i) * 1.0471976 + 0.5;
                near += fx_in(uv + vec2<f32>(cos(an), sin(an)) * rr).rgb;
            }
            near = near / 6.0;
            let around = sqrt(max(dot(near, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
            wall_e = f * smoothstep(0.06, 0.3, max(luma(c), around * 1.4)) * sm_amt;
            let src = c.rgb + near;
            wall_rgb = mix(src / max(max(src.r, max(src.g, src.b)), 1e-3), tint.rgb, colorize);
        } else if (sm_mode == M_REVEAL) {
            sm_k = smoothstep(sm_amt - 0.1, sm_amt, f);
        } else {
            sm_k = mix(1.0, f, sm_amt);
        }
    }

    let hue = c.rgb / max(max(c.r, max(c.g, c.b)), 1e-3);
    let ink = mix(hue, tint.rgb, colorize);
    let rgb = ink * edge + c.rgb * fill;
    let a = clamp(max(edge, c.a * fill), 0.0, 1.0);
    var out = vec4<f32>(rgb, a) * (mask * gain);
    if (sm_amt > 0.0) {
        out = max(out, vec4<f32>(wall_rgb * wall_e, wall_e) * (mask * gain)) * sm_k;
    }
    return out;
}
