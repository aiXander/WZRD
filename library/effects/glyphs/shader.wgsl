// glyphs — brightness to characters.
// Library footage effect. Audio: drive `contrast`.
//
// The canvas splits into cells of 7 × `scale` whole pixels (5×5 glyph + a gap);
// 5 taps across each cell pick one of ten glyphs from a ramp ordered by ink.
// Bitmaps are u32s, bit (x + 5 y); the darkest band is empty, so black is black.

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

// The colour at full brightness, so a dark pixel can still light a line.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let scale = max(round(f_param(0u) / 7.0), 1.0);
    let contrast = max(f_param(1u), 0.2);
    let colorize = clamp(f_param(2u), 0.0, 1.0);
    let blacks = f_param(3u);
    let gain = f_param(4u);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let cell_px = 7.0 * scale;
    let px = floor(uv * res);
    let cell = floor(px / cell_px);
    let centre = (cell + vec2<f32>(0.5)) * cell_px / res;
    let d = 0.28 * cell_px / res;
    let rgb = (tap(centre).rgb * 2.0 + tap(centre + d).rgb + tap(centre - d).rgb
             + tap(centre + vec2<f32>(d.x, -d.y)).rgb + tap(centre + vec2<f32>(-d.x, d.y)).rgb) / 6.0;
    let l = sqrt(max(dot(rgb, LUMA), 0.0));
    let v = pow(scurve((l - blacks) / max(1.0 - blacks, 1e-3), contrast), 0.8);

    var ramp = array<u32, 10>(0u, 4194304u, 131200u, 14336u, 459200u, 4357252u, 18157905u, 11512810u, 22511061u, 33423231u);
    let glyph = ramp[u32(clamp(floor(v * 10.0), 0.0, 9.0))];
    let g = floor((px - cell * cell_px) / scale) - vec2<f32>(1.0);
    var on = 0.0;
    if (g.x >= 0.0 && g.x < 5.0 && g.y >= 0.0 && g.y < 5.0) {
        on = f32((glyph >> u32(g.x + 5.0 * g.y)) & 1u);
    }
    let tint = c_param(0u).rgb;
    let colour = mix(hue_of(rgb), tint * tint, colorize) * (0.45 + 0.55 * v);
    return vec4<f32>(colour * on, on) * (mask * gain);
}
