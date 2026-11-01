// halftone — a spot-function screen, not a grid of sampled cells.
// Library footage effect. Audio: drive `size`.
//
// Each pixel compares a slightly blurred clip value with a fixed cosine screen
// (0.5 + 0.25 (cos u + cos v)): dots grow, touch and invert into holes the way
// a real plate does, with no cell edges to pop between frames. The screen stays
// put, so only dot sizes move: boil in the clip reads as the dots breathing.
// Light mixes additively, so the plates are R/G/B rather than CMY.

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

// The colour at full brightness, so a dark pixel can still light a line.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

const TAU: f32 = 6.2831853;

fn screen(p: vec2<f32>, turns: f32, size: f32) -> f32 {
    let a = turns * TAU;
    let ca = cos(a);
    let sa = sin(a);
    let q = vec2<f32>(p.x * ca - p.y * sa, p.x * sa + p.y * ca) / size * TAU;
    return 0.5 + 0.25 * (cos(q.x) + cos(q.y));
}

// Biased so value 0 gives no dot at all and value 1 a solid plate.
fn dots(v: f32, s: f32, aa: f32) -> f32 {
    return smoothstep(s - aa, s + aa, v * (1.0 + 2.0 * aa) - aa);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let size = max(f_param(0u), 2.0);
    let mode = round(f_param(1u));
    let angle = f_param(2u);
    let curve = max(f_param(3u), 0.1);
    let gain = f_param(4u);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    let r = size * 0.35 / res;
    let rgb = (fx_in(uv).rgb * 2.0
             + tap(uv + vec2<f32>(r.x, r.y)).rgb + tap(uv + vec2<f32>(-r.x, r.y)).rgb
             + tap(uv + vec2<f32>(r.x, -r.y)).rgb + tap(uv + vec2<f32>(-r.x, -r.y)).rgb) / 6.0;
    let aa = min(1.1 / size, 0.3);
    var col = vec3<f32>(0.0);
    if (mode < 0.5) {
        let e = pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(0.5 * curve));
        col = vec3<f32>(dots(e.r, screen(p, angle + 15.0 / 360.0, size), aa),
                        dots(e.g, screen(p, angle + 45.0 / 360.0, size), aa),
                        dots(e.b, screen(p, angle + 75.0 / 360.0, size), aa));
    } else {
        let v = pow(max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0), 0.5 * curve);
        let plate = dots(v, screen(p, angle + 45.0 / 360.0, size), aa);
        let tint = c_param(0u).rgb;
        col = plate * select(hue_of(rgb), tint * tint, mode > 1.5);
    }
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
}
