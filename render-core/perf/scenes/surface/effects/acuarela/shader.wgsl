// acuarela — the clip as a watercolour painting (Resolume's Acuarela).
// Library clip effect. Audio: drive `wash`.
//
// One pass, 9 clip taps and 3 noise reads per pixel (a Kuwahara paint filter costs
// several times that):
//   wobble  the sampling point wanders by a fixed low-frequency noise, so straight
//           edges turn hand-painted. Fixed to the wall: the clip moves under it.
//   wash    8 taps on a spiral disc + the centre, averaged: colour melts and bleeds a
//           little past its shapes.
//   layers  the wash's brightness settles into that many soft-edged levels (0 = a
//           smooth wash); below the first level it stays smooth.
//   edge    pigment gathers in a rim just inside each level's edge and each shape's
//           border: richer colour, a touch more light.
//   grain   paper: fine tooth and broad blotches of thinner pigment, fixed to the wall.
// Black stays black: every step scales the clip's own light.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the wall's
// map; Grain uses the map as the paper (pigment settles on its white, thins off it).

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
fn clamp_box(uv: vec2<f32>) -> vec2<f32> { return clamp(uv, box_lo(), box_hi()); }

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell) + 4096))) * 2.3283064e-10;
}
// Bilinear value noise, two decorrelated channels in 0..1.
fn vnoise2(p: vec2<f32>) -> vec2<f32> {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i), hash22(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)), hash22(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

// 8 points of a golden-angle spiral on the unit disc (radius √((i + 1) / 8)).
const DISC = array<vec2<f32>, 8>(
    vec2<f32>(-0.2607, 0.2388), vec2<f32>(0.0437, -0.4981), vec2<f32>(0.3723, 0.4862), vec2<f32>(-0.6974, -0.1170),
    vec2<f32>(0.6661, -0.4259), vec2<f32>(-0.2212, 0.8372), vec2<f32>(-0.4447, -0.8234), vec2<f32>(0.9353, 0.3540));

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) {
        return vec4<f32>(0.0);
    }
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let h = vec2<f32>(1.0 / aspect, 1.0);          // canvas heights → uv
    let p = uv * vec2<f32>(aspect, 1.0);           // square canvas space, 1 = height

    // Wobble: up to 1.2 % of the height, in ~1/7-height swells.
    let wander = (vnoise2(p * 7.0 + region_seed() * 13.0) - 0.5) * (f_param(3u) * 0.024);
    let at = uv + wander * h;

    // Wash: a disc of up to 2 % of the height.
    let r = f_param(0u) * 0.02;
    let centre = fx_in(clamp_box(at));
    var sum = centre;
    for (var i = 0; i < 8; i++) {
        sum += fx_in(clamp_box(at + DISC[i] * r * h));
    }
    let wash = sum / 9.0;
    let a = max(wash.a, 1e-4);
    var col = wash.rgb / a;
    let l = dot(col, LUMA);
    if (l <= 1e-5) {
        return vec4<f32>(0.0);
    }

    // Layers: brightness (perceptual) settles into soft-edged levels; hue is kept. Below
    // the first level the wash stays smooth, so dim parts of a clip aren't cut to black.
    // Each level keeps a quarter of its own gradient (wet-in-wet), and carries a rim of
    // gathered pigment just inside its outer edge.
    var tone = sqrt(l);
    var rim = 0.0;
    let n = round(f_param(1u));
    let s = tone * n;
    if (n >= 1.0 && s >= 1.0) {
        let f = s - floor(s);
        tone = mix(tone, (floor(s) + smoothstep(0.25, 0.75, f)) / n, 0.75);
        rim = smoothstep(0.55, 0.75, f) * (1.0 - smoothstep(0.8, 1.0, f));
    }
    // Pigment also gathers where the centre stands out above its own wash (a shape's border).
    let lc = dot(centre.rgb / max(centre.a, 1e-4), LUMA);
    rim = max(rim, smoothstep(0.02, 0.25, sqrt(max(lc, 0.0)) - sqrt(l))) * f_param(2u);
    col *= (tone * tone) / l;
    let grey = dot(col, LUMA);
    col = max(mix(vec3<f32>(grey), col, f_param(5u) * (1.0 + 0.8 * rim)), vec3<f32>(0.0)) * (1.0 + 0.6 * rim);

    // Paper: fine tooth (3 px cells) and broad blotches, both fixed to the wall.
    let g = f_param(4u);
    var light = mask * f_param(6u);
    if (g > 0.0) {
        let tooth = hash22(floor(uv * res / 3.0)).x;
        let blotch = vnoise2(p * 26.0 + 5.0).x;
        light *= 1.0 - g * (0.45 * tooth * tooth + 0.5 * smoothstep(0.35, 0.9, blotch));
    }
    let map_amt = clamp(f_param(9u), 0.0, 1.0);
    if (map_amt > 0.0) {
        let mode = u32(f_param(8u) + 0.5);
        let field = conditioning_field(u32(f_param(7u) + 0.5), uv, select(0.0, 0.003, mode == 2u));
        if (mode == 0u) {
            light *= mix(1.0, field, map_amt);
        } else if (mode == 1u) {
            light *= smoothstep(map_amt - 0.1, map_amt, field);
        } else {
            light *= mix(1.0, 0.35 + 1.1 * field, map_amt);
        }
    }
    return vec4<f32>(col * a, a) * light;
}
