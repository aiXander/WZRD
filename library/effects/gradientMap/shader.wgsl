// gradientMap — one or three inks instead of a million colours.
// Library footage effect. Audio: drive `scroll` (or `repeat`).
//
// Luma, shaped by a black point and S-curve, indexes black → shadow → mid →
// high, mixed in the encoded space the hex values are picked in. The ramp
// always starts at black so the darks stay dark. Repeat folds the luma into a
// triangle wave and scroll slides it: bands of colour crawl over the forms.

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
// Neighbour reads clamp into the box, or its edge pulls in a dark seam.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

// x^c / (x^c + (1-x)^c): contrast that keeps 0 at 0 and 1 at 1. The pre-lift puts
// the pivot at 0.38, not 0.5: footage sits low and would otherwise crush.
fn scurve(x0: f32, c: f32) -> f32 {
    let x = pow(clamp(x0, 0.0, 1.0), 0.72);
    let p = pow(x, c);
    let q = pow(1.0 - x, c);
    return p / max(p + q, 1e-4);
}

fn tri(v: f32) -> f32 {
    return 1.0 - abs(1.0 - (v - 2.0 * floor(v * 0.5)));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let blacks = f_param(0u);
    let contrast = max(f_param(1u), 0.2);
    let repeat_n = f_param(2u);
    let scroll = f_param(3u);
    let amount = clamp(f_param(4u), 0.0, 1.0);
    let gain = f_param(5u);

    let c = fx_in(uv);
    let straight = max(c.rgb / max(c.a, 1e-4), vec3<f32>(0.0));
    let l = dot(sqrt(straight), LUMA);
    let x = scurve((l - blacks) / max(1.0 - blacks, 1e-3), contrast);
    let bars = (state.time * state.bpm / 240.0) % 512.0;
    let t = tri(x * repeat_n + bars * scroll) * 3.0;

    var enc = vec3<f32>(0.0);
    if (t < 1.0) { enc = c_param(0u).rgb * t; }
    else if (t < 2.0) { enc = mix(c_param(0u).rgb, c_param(1u).rgb, t - 1.0); }
    else { enc = mix(c_param(1u).rgb, c_param(2u).rgb, t - 2.0); }
    // Scrolled bands would otherwise light what the clip leaves black.
    let lit = enc * enc * smoothstep(0.0, 0.1, x);
    return vec4<f32>(mix(straight, lit, amount) * c.a, c.a) * (mask * gain);
}
