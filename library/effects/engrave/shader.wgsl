// engrave — a line screen: one family of lines carries the whole picture.
// Library footage effect. Audio: drive `warp`.
//
// Lines are level sets of a rotated coordinate; their half-width is the
// (blurred) brightness, and adding that brightness to the coordinate bends them
// over the image like a relief. Mostly black, so it stacks and reads from far.
// fwidth comes before any branch: a line keeps a clean edge at any warp.
// Surface (`map`, `map_mode`, `map_amount`): one conditioning map read, only
// while the fader is up (a uniform branch, so fwidth stays legal). Mask /
// Reveal gate the lines; Relief bends both line sets over the wall's field
// (the relief of the stone instead of the clip's); Trace swells the lines
// wherever the wall has a line of its own, so its drawing shows engraved.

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

const TAU: f32 = 6.2831853;

fn line_at(y: f32, w: f32, aa: f32) -> f32 {
    // Biased so width 0 is no line at all and width 1 a solid fill.
    let d = abs(y - floor(y) - 0.5) * 2.0;
    let edge = w * (1.0 + 2.0 * aa);
    return 1.0 - smoothstep(edge - 2.0 * aa, edge, d);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let spacing = max(f_param(0u), 2.0);
    let angle = f_param(1u) * TAU;
    let warp = f_param(2u);
    let contrast = max(f_param(3u), 0.2);
    let cross_amt = clamp(f_param(4u), 0.0, 1.0);
    let colorize = clamp(f_param(5u), 0.0, 1.0);
    let gain = f_param(6u);
    let map_mode = round(f_param(8u));
    let amount = clamp(f_param(9u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    let r = spacing * 0.55 / res;
    let rgb = (tap(uv).rgb * 2.0
             + tap(uv + vec2<f32>(r.x, r.y)).rgb + tap(uv + vec2<f32>(-r.x, r.y)).rgb
             + tap(uv + vec2<f32>(r.x, -r.y)).rgb + tap(uv + vec2<f32>(-r.x, -r.y)).rgb) / 6.0;
    let l = sqrt(max(dot(rgb, LUMA), 0.0));
    let v = scurve(l, contrast);

    let ca = cos(angle);
    let sa = sin(angle);
    var y1 = (p.x * sa + p.y * ca) / spacing + warp * v;
    var y2 = (p.x * ca - p.y * sa) / spacing - warp * v;
    // Surface: one map read while the fader is up.
    var lift = 1.0;     // Mask / Reveal
    var trace = 0.0;    // Trace: the wall's own lines
    if (amount > 0.0) {
        let id = u32(f_param(7u));
        if (map_mode < 1.5) {
            let f = conditioning_field(id, uv, spacing / res.y);
            lift = select(mix(1.0, f, amount), smoothstep(amount - 0.1, amount, f), map_mode > 0.5);
        } else if (map_mode < 2.5) {
            let f = conditioning_field(id, uv, 2.0 * spacing / res.y);
            y1 = y1 + amount * 3.0 * f;
            y2 = y2 - amount * 3.0 * f;
        } else {
            // lit by the clip: no clip light, no line (black stays black)
            trace = amount * conditioning_field(id, uv, 1.0 / res.y) * smoothstep(0.03, 0.2, l);
        }
    }
    let aa1 = clamp(fwidth(y1) * 1.2, 0.02, 0.5);
    let aa2 = clamp(fwidth(y2) * 1.2, 0.02, 0.5);
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }

    let a = line_at(y1, v * 0.8, aa1);
    let b = line_at(y2, max(v - 0.55, 0.0) * 1.2, aa2) * cross_amt;
    let on = clamp(max(a, b), 0.0, 1.0);
    let tint = c_param(0u).rgb;
    let colour = mix(hue_of(rgb), tint * tint, colorize);
    if (amount > 0.0) {
        // Trace: a wall line swells the line it crosses, toward the tint.
        let tr = line_at(y1, trace * 0.9, aa1) * trace;
        let on_s = clamp(max(on, tr), 0.0, 1.0) * lift;
        let col_s = mix(tint * tint, colour, on / max(max(on, tr), 1e-4));
        return vec4<f32>(col_s * on_s, on_s) * (mask * gain);
    }
    return vec4<f32>(colour * on, on) * (mask * gain);
}
