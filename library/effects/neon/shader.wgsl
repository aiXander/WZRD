// neon — the clip's shapes bent into neon tubes.
// Library footage effect. Audio: drive `glow`.
//
// Tubes are a few contour lines of a wide blur of the clip's brightness: a
// heavy blur makes the contours long smooth bends with no crumbs, which is what
// glass tubing looks like. Distance to the nearest contour is measured in pixels
// (field / its own fwidth, taken before any branch), so every tube holds its
// width: a white-hot core, a coloured sheath, and a halo that decays to a floor
// so it never lights the wall as a rectangle. Colour comes from the contour's
// level (a 4-colour palette), the clip, or one tint. Tubes buzz on their own
// phases and an occasional patch drops out and stutters back: never the whole
// wall at once.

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

fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(floor(cell))))) * 2.3283064e-10;
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash22(i).x;
    let b = hash22(i + vec2<f32>(1.0, 0.0)).x;
    let c = hash22(i + vec2<f32>(0.0, 1.0)).x;
    let d = hash22(i + vec2<f32>(1.0, 1.0)).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

const DISC = array<vec2<f32>, 15>(vec2<f32>(0.1826, 0.0000), vec2<f32>(-0.2332, 0.2136), vec2<f32>(0.0357, -0.4067), vec2<f32>(0.2939, 0.3833), vec2<f32>(-0.5393, -0.0954), vec2<f32>(0.5109, -0.3250), vec2<f32>(-0.1709, 0.6357), vec2<f32>(-0.3259, -0.6275), vec2<f32>(0.7071, 0.2582), vec2<f32>(-0.7356, 0.3037), vec2<f32>(0.3546, -0.7578), vec2<f32>(0.2621, 0.8355), vec2<f32>(-0.7898, -0.4577), vec2<f32>(0.9266, -0.2037), vec2<f32>(-0.5655, 0.8043));

fn palette(k: f32) -> vec3<f32> {
    let i = u32(k - 4.0 * floor(k / 4.0));
    let c = c_param(i).rgb;
    return c * c;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let levels = max(f_param(0u), 1.0);
    let blur = max(f_param(1u), 1.0);
    let width = max(f_param(2u), 0.5);
    let glow = max(f_param(3u), 0.0);
    let blacks = f_param(4u);
    let core = clamp(f_param(5u), 0.0, 1.0);
    let buzz = clamp(f_param(6u), 0.0, 1.0);
    let dropout = clamp(f_param(7u), 0.0, 1.0);
    let mode = round(f_param(8u));
    let colour_mode = round(f_param(9u));
    let gain = f_param(10u);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    // 15 taps on a golden-angle disc of radius 2 × blur: even coverage, so a
    // small bright window blurs into a round blob instead of a 6-pointed star
    var disc = DISC;
    let rad = blur * 2.0;
    var acc = 0.0;
    var body = vec3<f32>(0.0);
    // the field's slope from the same taps (least squares on the disc; fwidth
    // of the blur is per 2×2 quad and combs flat walls into hatching)
    var grad = vec2<f32>(0.0);
    for (var i = 0; i < 15; i = i + 1) {
        let o = disc[i];
        let t = tap(uv + o * rad / res);
        let l = sqrt(max(dot(t.rgb, LUMA), 0.0));
        acc += l;
        body += t.rgb;
        grad += o * l;
    }
    let wsum = 15.0;
    // Σ o oᵀ = (7.5 / 2) I on this disc, in units of rad
    grad = grad / (3.75 * rad);
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let g = acc / wsum;
    let v = clamp((g - blacks) / max(1.0 - blacks, 1e-3), 0.0, 1.0);
    if (v <= 0.0) { return vec4<f32>(0.0); }
    // contour field: level k sits at v = (k + 0.5) / levels; its slope per pixel
    let f = v * levels;
    let fw = max(length(grad) * levels / max(1.0 - blacks, 1e-3), 1e-5);

    let k = floor(f);
    // distance to the nearest contour (between level k and k+1, at f = k + 0.5... use fract)
    let fr = f - k;
    let dist_px = abs(fr - 0.5) / fw;
    // the contour that is nearest, for its colour
    let lev = k;

    // tube profile, in pixels
    let x = dist_px / width;
    let core_i = exp(-x * x * 4.0);
    let sheath = exp(-x * x);
    // the halo only around a steep, well-defined contour: on a plateau the field
    // hovers near a level over a wide area, and its halo would fill it
    let halo = max(exp(-dist_px / (width * 2.0 + 5.0 * glow)) - 0.1, 0.0) / 0.9 * smoothstep(0.025, 0.09, fw);

    // which colour this tube burns
    var tube = palette(lev);
    if (colour_mode > 0.5 && colour_mode < 1.5) {
        let h = hue_of(body / wsum);
        tube = h * h;
    } else if (colour_mode > 1.5) {
        tube = palette(0.0);
    }

    // buzz and dropout: a slow spatial field, so a stretch of tube flickers
    // together and its neighbours don't
    let t = state.time % 600.0;
    let seg = p / 90.0 + vec2<f32>(lev * 3.7, lev * 1.3);
    let ph = vnoise(seg) * 6.2831853;
    let hum = 1.0 - buzz * 0.18 * (0.5 + 0.5 * sin(t * 37.0 + ph * 3.0)) * (0.5 + 0.5 * sin(t * 2.3 + ph));
    // dropout: per 0.4 s epoch, a patch of tube may stutter off. Rare, local.
    let ep = floor(t * 2.5);
    let dn = vnoise(seg * 0.7 + vec2<f32>(ep * 17.0, ep * 5.0));
    let stutter = step(0.5, fract(t * 11.0 + ph));
    let off = smoothstep(1.0 - dropout * 0.22, 1.0 - dropout * 0.22 + 0.03, dn) * (0.6 + 0.4 * stutter);
    let lit = hum * (1.0 - off);

    var col = vec3<f32>(0.0);
    if (mode < 0.5) {
        // lit: hot core toward white, coloured sheath, coloured halo
        col = (mix(tube, vec3<f32>(1.0), core) * core_i * 1.2 + tube * sheath * 0.9 + tube * halo * glow * 0.35) * lit;
    } else {
        // unlit glass: two thin edges of the tube, faint, no glow
        let e = abs(x - 0.75);
        let rim = exp(-e * e * 40.0);
        col = tube * rim * 0.55;
    }
    // fade tubes out in near-black so the dimmest contour doesn't sit on the floor
    col = col * smoothstep(0.0, 0.08, v);
    // a contour on a near-flat stretch is ill-defined: it wanders with every bit
    // of boil and its halo floods the plateau. Tubes need a real slope.
    col = col * smoothstep(0.012, 0.04, fw);
    col = 1.0 - exp(-max(col, vec3<f32>(0.0)) * 1.4);
    let a = clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0);
    return vec4<f32>(col, a) * (mask * gain);
}
