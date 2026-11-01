// riso — two inks, a bit off register.
// Library footage effect. Audio: drive `offset`.
//
// Warm and cool separations of the clip, each read at its own offset and
// thresholded against its own random grain field. A static screen means only
// the image moves through it; `boil` re-rolls it at a low frame rate for a hand
// feel (fine grain, so the average brightness holds).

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

// x^c / (x^c + (1-x)^c): contrast that keeps 0 at 0 and 1 at 1. The pre-lift puts
// the pivot at 0.38, not 0.5: footage sits low and would otherwise crush.
fn scurve(x0: f32, c: f32) -> f32 {
    let x = pow(clamp(x0, 0.0, 1.0), 0.72);
    let p = pow(x, c);
    let q = pow(1.0 - x, c);
    return p / max(p + q, 1e-4);
}

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let grain = max(f_param(0u), 1.0);
    let offset_px = f_param(1u);
    let contrast = max(f_param(2u), 0.2);
    let blacks = f_param(3u);
    let speckle = clamp(f_param(4u), 0.0, 1.0);
    let boil = f_param(5u);
    let gain = f_param(6u);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let o = vec2<f32>(0.8, -0.6) * offset_px / res;
    let a_rgb = sqrt(max(tap(uv + o).rgb, vec3<f32>(0.0)));
    let b_rgb = sqrt(max(tap(uv - o).rgb, vec3<f32>(0.0)));
    let va = scurve((dot(a_rgb, vec3<f32>(0.62, 0.33, 0.05)) - blacks) / max(1.0 - blacks, 1e-3), contrast);
    let vb = scurve((dot(b_rgb, vec3<f32>(0.05, 0.33, 0.62)) - blacks) / max(1.0 - blacks, 1e-3), contrast);

    let frame = floor((state.time % 600.0) * boil);
    let cell = floor(uv * res / grain) + vec2<f32>(frame * 11.0, frame * 17.0);
    let n = hash22(cell);
    let ink_a = c_param(0u).rgb;
    let ink_b = c_param(1u).rgb;
    // speckle 1 is pure grain; lower flattens the plate and leaves grain at its edges
    let ta = 0.5 + (n.x - 0.5) * speckle;
    let tb = 0.5 + (n.y - 0.5) * speckle;
    let col = ink_a * ink_a * step(ta, va) * step(0.01, va) + ink_b * ink_b * step(tb, vb) * step(0.01, vb);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
}
