// isoLines — the clip's brightness as a contour map.
// Library footage effect. Audio: drive `drift` or `levels`.
//
// A 9-tap blur makes a height field; lines are its level sets, divided by the
// field's own derivative so they hold one width on any slope. Takes nearly all
// the clip's information away and keeps its motion: forms still move, as lines.
// A contour moves a long way for a small brightness change, so this is the
// most boil-sensitive of the footage effects: a noisy clip wants more `blur`
// and fewer `levels`. fwidth comes before any branch.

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

// The colour at full brightness, so a dark pixel can still light a line.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

const RING_COS = array<f32, 8>(1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071, 0.0, 0.7071);
const RING_SIN = array<f32, 8>(0.0, 0.7071, 1.0, 0.7071, 0.0, -0.7071, -1.0, -0.7071);

fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h);
    let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let levels = max(f_param(0u), 1.0);
    let blur = max(f_param(1u), 0.25);
    let width = f_param(2u);
    let blacks = f_param(3u);
    let drift = f_param(4u);
    let colorize = clamp(f_param(5u), 0.0, 1.0);
    let fill = f_param(6u);
    let gain = f_param(7u);

    var cs = RING_COS;
    var sn = RING_SIN;
    let r = blur / max(state.resolution.xy, vec2<f32>(1.0));
    var rgb = tap(uv).rgb;
    for (var i = 0; i < 8; i = i + 1) {
        rgb += tap(uv + vec2<f32>(cs[i], sn[i]) * r).rgb;
    }
    rgb /= 9.0;
    let h = sqrt(max(dot(rgb, LUMA), 0.0));
    let bars = (state.time * state.bpm / 240.0) % 512.0;
    let n = h * levels + bars * drift;
    let w = fwidth(n);
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }

    let f = n - floor(n);
    let d = min(f, 1.0 - f);
    let line = 1.0 - smoothstep(0.0, 1.0, d / max(w * width, 1e-4));
    let env = smoothstep(blacks, blacks + 0.06, h);
    let colour = mix(hue_of(rgb), oklch(0.82, 0.14, 0.6 + floor(n) * 0.55), colorize);
    let shade = fill * f * f;
    let col = colour * (line + shade) * env;
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
}
