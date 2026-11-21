// rotoscope — footage redrawn as an animated drawing (after Waking Life).
// Library footage effect. Audio: drive `wobble`.
//
// Memory (half resolution) holds the current drawing: the clip flattened by a soft
// Kuwahara filter built from the clip's mips (8 sectors, mean + spread each, the calm
// sectors win), so areas go flat and edges stay cut. It is redrawn `fps` times a
// second and held in between ("on twos"), each drawing traced through its own small
// warp, so shapes swim and boil like hand-traced frames. `effect()` then paints it in
// flat Oklab inks (tone bands × 12 hues × chroma steps; the lowest band is no light)
// and draws the ink line where the flattened picture steps, on its own slightly
// different warp (line and paint never register exactly) with a pressure that leans
// and lifts. `recolor` swaps the clip's hues for a two-colour ramp, so any clip lands
// in one palette. `decay` (retention per second = decay⁴) lets earlier drawings ghost.
// The two places this effect reads its clip: sharp, and softened to a feature size.
fn fx_in(uv: vec2<f32>) -> vec4<f32> { return sample_image(uv); }
fn fx_soft(uv: vec2<f32>, blur: f32) -> vec4<f32> { return sample_image_blur(uv, blur); }
// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
fn soft(uv: vec2<f32>, blur: f32) -> vec3<f32> {
    return max(fx_soft(clamp(uv, box_lo(), box_hi()), blur).rgb, vec3<f32>(0.0));
}
const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);
const TAU: f32 = 6.2831853;

fn pcg2(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    return v;
}
fn hash22(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2(vec2<u32>(vec2<i32>(floor(p)) + vec2<i32>(32768)))) * 2.3283064e-10;
}
// Smooth 2-vector noise in -1..1; `e` re-rolls it (one roll per drawing).
fn wob(p: vec2<f32>, e: f32) -> vec2<f32> {
    let q = p + vec2<f32>(e * 37.0, e * 71.0);
    let i = floor(q);
    let f = q - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash22(i);
    let b = hash22(i + vec2<f32>(1.0, 0.0));
    let c = hash22(i + vec2<f32>(0.0, 1.0));
    let d = hash22(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 2.0 - 1.0;
}

// Which drawing we are on: the picture is redrawn `fps` times a second and held between.
fn drawing(t: f32) -> f32 { return floor(t * clamp(f_param(4u), 1.0, 60.0)); }

// Soft Kuwahara from the clip's mips: eight sectors around the pixel, each a mean and
// a spread; the calm sectors win, so areas flatten and edges stay cut.
fn flatten(uv: vec2<f32>, r_px: f32) -> vec3<f32> {
    let res = state.resolution.xy;
    let bl = r_px / res.y;
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var k = 0; k < 8; k++) {
        let ang = (f32(k) + 0.5) * TAU / 8.0;
        let o = vec2<f32>(cos(ang), sin(ang)) * r_px / res;
        let m = soft(uv + o * 0.75, bl * 0.8);
        let a = sqrt(soft(uv + o * 0.35, bl * 0.35));
        let b = sqrt(soft(uv + o * 1.15, bl * 0.35));
        let ms = sqrt(m);
        let dv = dot(a - ms, a - ms) + dot(b - ms, b - ms) + dot(a - b, a - b);
        let w = pow(1.0 / (dv + 2e-4), 3.0);
        acc += m * w;
        wsum += w;
    }
    return acc / max(wsum, 1e-20);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    let d = drawing(state.time);
    if (feedback_age() > 0u && d == drawing(state.time - state.dt)) {
        return sample_feedback(uv);          // held: the same drawing
    }
    let res = state.resolution.xy;
    let wobble = clamp(f_param(3u), 0.0, 1.0);
    // each drawing is traced a little differently: shapes swim by a few pixels
    let shift = wob(uv * res / 170.0, d) * wobble * 7.0 / res;
    let c = flatten(uv + shift, clamp(f_param(0u), 2.0, 60.0));
    // decay: how much of the drawings before stays in the paint (per second: decay⁴)
    let dec = clamp(f_param(7u), 0.0, 1.0);
    let keep = select(pow(dec, 4.0 / clamp(f_param(4u), 1.0, 60.0)), 0.0, dec <= 0.0 || feedback_age() == 0u);
    return vec4<f32>(mix(c, max(sample_feedback(uv).rgb, vec3<f32>(0.0)), keep), 1.0);
}

fn to_oklab(c: vec3<f32>) -> vec3<f32> {
    let lms = pow(max(vec3<f32>(
        0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b,
        0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b,
        0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b), vec3<f32>(0.0)), vec3<f32>(1.0 / 3.0));
    return vec3<f32>(
        0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z,
        1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z,
        0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z);
}
fn from_oklab(lab: vec3<f32>) -> vec3<f32> {
    let l = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l3 = l * l * l; let m3 = m * m * m; let s3 = s * s * s;
    return max(vec3<f32>(
        4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
        -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
        -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3), vec3<f32>(0.0));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let tones = clamp(round(f_param(1u)), 2.0, 8.0);
    let line = clamp(f_param(2u), 0.0, 1.0);
    let wobble = clamp(f_param(3u), 0.0, 1.0);
    let recolor = clamp(f_param(5u), 0.0, 1.0);
    let sat = max(f_param(6u), 0.0);
    let gain = f_param(8u);
    let map_amount = clamp(f_param(11u), 0.0, 1.0);
    let res = state.resolution.xy;
    let px = 1.0 / res;
    let d = drawing(state.time);

    // ── paint: flat tone bands × flat hue patches, in Oklab ───────────────
    let c = max(sample_feedback_blur(uv, 2.0 / res.y).rgb, vec3<f32>(0.0));
    let lab = to_oklab(c);
    let band = floor(clamp(lab.x * 1.06, 0.0, 0.999) * tones);
    let level = band / (tones - 1.0);
    let chroma = length(lab.yz) * sat;
    let cq = min(floor(chroma / 0.05 + 0.5) * 0.05, 0.32);
    let hq = (floor(atan2(lab.z, lab.y) / TAU * 12.0) + 0.5) / 12.0 * TAU;
    let lq = level * 0.92;
    // a band's colour is fullest in the middle tones, like gouache
    let flat = from_oklab(vec3<f32>(lq, vec2<f32>(cos(hq), sin(hq)) * cq * (0.4 + 0.6 * sin(level * 3.14159)))) * step(0.5, band);
    let sh = c_param(0u).rgb;
    let li = c_param(1u).rgb;
    let ramp = mix(sh * sh, li * li, level) * (0.2 + 0.8 * level) * step(0.5, band);
    var col = max(mix(flat, ramp, recolor), vec3<f32>(0.0));

    // ── ink: the line layer is traced on its own, a hair off the paint ────
    if (line > 0.0) {
        let luv = uv + wob(uv * res / 90.0, d + 11.0) * wobble * 2.5 * px;
        let w = px * (1.2 + 2.2 * line);
        let cl = sqrt(max(sample_feedback(luv - vec2<f32>(w.x, 0.0)).rgb, vec3<f32>(0.0)));
        let cr = sqrt(max(sample_feedback(luv + vec2<f32>(w.x, 0.0)).rgb, vec3<f32>(0.0)));
        let cu = sqrt(max(sample_feedback(luv - vec2<f32>(0.0, w.y)).rgb, vec3<f32>(0.0)));
        let cd = sqrt(max(sample_feedback(luv + vec2<f32>(0.0, w.y)).rgb, vec3<f32>(0.0)));
        let g = length(cr - cl) + length(cd - cu);
        // pressure: the pen leans and lifts along the stroke
        let press = 0.75 + 0.5 * wob(uv * res / 40.0, d + 5.0).x * wobble;
        let th = mix(0.30, 0.10, line) * press;
        let ln = smoothstep(th, th * 1.5, g);
        let ink = c_param(2u).rgb;
        col = mix(col, ink * ink, ln);
    }

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(9u)), uv, 0.004);
        if (u32(f_param(10u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
