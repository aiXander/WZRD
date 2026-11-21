// rotoCel — footage redrawn as cel animation (after Waking Life / A Scanner Darkly).
// Library footage effect. Audio: drive `wobble`.
//
// The first step also takes a difference of Gaussians across the form, and the steps along
// the form smooth it along the line (flow-based DoG): coherent ink lines in the memory's
// alpha. `effect()` paints the flattened picture in flat inks (tone bands, colour on a coarse
// Oklab lattice, every step cut crisp; the lowest band is no light), pushes shadows cool and
// lights warm (`mood`), and draws the line on its own small warp so ink and paint never quite
// register. `detail` bands the light against its surroundings, so pale walls and dark doorways
// still break into shapes. `decay` (retention per second = decay⁴) lets the drawing before ghost
// into the paint.
// How it sees the picture (shared by the Style worlds effects). `blur_source` hands the
// engine the clip's structure tensor, so one blurred read gives the smoothed tensor: which way
// the form runs at this spot, and how strongly. The memory (half resolution, four steps a
// frame; `feedback_age() % 4` is the step) then runs a flow-aligned bilateral filter: across
// the form from the clip, along it, across, along. What is alike merges into flat shapes and
// edges stay cut where the picture cuts them (`simplify` = the filter's reach). The drawing is redone `fps` times a second and
// held in between (every step returns its own texel), so footage moves like drawn frames.
fn fx_in(uv: vec2<f32>) -> vec4<f32> { return sample_image(uv); }
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
// the clip in a perceptual (square-root) space, edge-clamped
fn src(uv: vec2<f32>) -> vec3<f32> {
    let px = 1.0 / state.resolution.xy;
    return sqrt(max(fx_in(clamp(uv, box_lo() + px, box_hi() - px)).rgb, vec3<f32>(0.0)));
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
fn wob(p: vec2<f32>, e: f32) -> vec2<f32> {
    let q = p + vec2<f32>(e * 37.0, e * 71.0);
    let i = floor(q);
    let f = q - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i), hash22(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)), hash22(i + vec2<f32>(1.0, 1.0)), u.x), u.y) * 2.0 - 1.0;
}
fn drawing(t: f32) -> f32 { return floor(t * clamp(f_param(4u), 1.0, 60.0)); }

// The structure tensor of the clip (Sobel on the perceptual colour): the engine blurs
// this, so one blurred read gives the smoothed tensor = the local direction of form.
fn blur_source(uv: vec2<f32>) -> vec4<f32> {
    let px = 1.0 / state.resolution.xy;
    let gx = src(uv + vec2<f32>(px.x, 0.0)) - src(uv - vec2<f32>(px.x, 0.0));
    let gy = src(uv + vec2<f32>(0.0, px.y)) - src(uv - vec2<f32>(0.0, px.y));
    return vec4<f32>(dot(gx, gx), dot(gy, gy), dot(gx, gy), 1.0);
}
// xy = the tangent (along the form, in pixels), z = how directional the spot is (0..1)
fn flow(uv: vec2<f32>) -> vec3<f32> {
    let g = sample_image_blur(uv, 5.0 / state.resolution.y).xyz;
    let dd = sqrt((g.x - g.y) * (g.x - g.y) + 4.0 * g.z * g.z);
    let l1 = 0.5 * (g.x + g.y + dd);
    let l2 = 0.5 * (g.x + g.y - dd);
    var t = select(vec2<f32>(l1 - g.x, -g.z), vec2<f32>(-g.z, l1 - g.y), g.x > g.y);
    let n = length(t);
    t = select(vec2<f32>(0.0, 1.0), t / max(n, 1e-12), n > 1e-9);
    return vec3<f32>(t, select(0.0, (l1 - l2) / (l1 + l2), l1 + l2 > 1e-8));
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    let res = state.resolution.xy;
    let ft = feedback_texel();
    let lb = layer.layer_box;
    let me = vec2<i32>(floor((uv - lb.xy) / ft));
    let age = feedback_age();
    let stage = age % 4u;
    let d = drawing(state.time);
    if (age >= 4u && d == drawing(state.time - state.dt)) { return load_feedback(me); }
    let fl = flow(uv);
    let t = fl.xy;
    let n = vec2<f32>(-t.y, t.x);
    // simplify: how far alike colours merge (the filter's reach in space and in colour).
    // 0 = the reach of one texel, the source as it is; 1 = a few big shapes.
    let simp = clamp(f_param(0u), 0.0, 1.0);
    let sr = mix(0.04, 0.3, simp);
    let inv_sr = 1.0 / (2.0 * sr * sr);
    if (stage == 0u) {
        // from the clip, across the form: smooth what is alike, and take the line signal
        let wobble = clamp(f_param(3u), 0.0, 1.0);
        let p0 = uv + wob(uv * res / 170.0, d) * wobble * 6.0 / res;
        let c0 = src(p0);
        var acc = vec3<f32>(0.0); var ws = 0.0;
        var le = 0.0; var we = 0.0; var lr = 0.0; var wr = 0.0;
        for (var k = -4; k <= 4; k++) {
            let x = f32(k) * 1.5;
            let c = src(p0 + n * x / res);
            let dc = c - c0;
            let s0 = mix(0.9, 5.0, simp);
            let w = exp(-x * x / (2.0 * s0 * s0)) * exp(-dot(dc, dc) * inv_sr);
            acc += c * w; ws += w;
            let l = dot(c, LUMA);
            let a = exp(-x * x / (2.0 * 1.3 * 1.3)); let b = exp(-x * x / (2.0 * 2.08 * 2.08));
            le += l * a; we += a; lr += l * b; wr += b;
        }
        // decay: how much of the drawing before stays in the paint (per second: decay⁴)
        let dec = clamp(f_param(7u), 0.0, 1.0);
        let keep = select(pow(dec, 4.0 / clamp(f_param(4u), 1.0, 60.0)), 0.0, dec <= 0.0 || age < 4u);
        return vec4<f32>(mix(acc / ws, load_feedback(me).rgb, keep), le / we - 0.985 * lr / wr);
    }
    let own = load_feedback(me);
    let dir = select(t, n, stage == 2u);
    var acc = vec3<f32>(0.0); var ws = 0.0; var la = 0.0; var wl = 0.0;
    let s1 = mix(0.45, 3.4, simp);
    let reach = mix(1.0, 1.8, smoothstep(0.5, 1.0, simp));
    for (var k = -4; k <= 4; k++) {
        let x = f32(k);
        let s = sample_feedback(uv + dir * x * reach * ft);
        let dc = s.rgb - own.rgb;
        let w = exp(-x * x / (2.0 * s1 * s1)) * exp(-dot(dc, dc) * inv_sr);
        acc += s.rgb * w; ws += w;
        let g = exp(-x * x / 10.0);
        la += s.a * g; wl += g;
    }
    return vec4<f32>(acc / ws, select(la / wl, own.a, stage == 2u));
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

// How fast the drawing's colour changes per pixel here (Oklab), from two neighbour reads:
// the width every flat step is cut with. Explicit reads rather than derivatives, so a pixel
// at the edge of a region gets the same answer as one inside it.
fn lab_step(uv: vec2<f32>, lab: vec3<f32>) -> vec3<f32> {
    let px = 1.0 / state.resolution.xy;
    let a = sample_feedback(uv + vec2<f32>(px.x, 0.0)).rgb;
    let b = sample_feedback(uv + vec2<f32>(0.0, px.y)).rgb;
    return abs(to_oklab(a * a) - lab) + abs(to_oklab(b * b) - lab);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let tones = clamp(round(f_param(1u)), 2.0, 8.0);
    let line = clamp(f_param(2u), 0.0, 1.0);
    let wobble = clamp(f_param(3u), 0.0, 1.0);
    let sat = max(f_param(6u), 0.0);
    let gain = f_param(8u);
    let map_amount = clamp(f_param(12u), 0.0, 1.0);
    let res = state.resolution.xy;
    let d = drawing(state.time);

    let m = sample_feedback(uv);
    let lab = to_oklab(m.rgb * m.rgb);
    // flat inks: tone in bands, colour on a coarse lattice, every step cut crisp
    // detail: light is banded against its surroundings (its difference from a wide blur of
    // the drawing is amplified first), so a low-contrast facade or a dark doorway still
    // breaks into shapes instead of falling into one band
    let detail = clamp(f_param(9u), 0.0, 1.0) * 3.0;
    // less of it beside a strong edge (where it would draw a halo), and never more than a band
    var amp = 0.0; var lift = 0.0;
    if (detail > 0.0) {
        let wide = sample_feedback_blur(uv, 0.02).rgb;
        let tg = sample_image_blur(uv, 0.02);
        amp = detail / (1.0 + sqrt(max(tg.x + tg.y, 0.0)) * 20.0);
        let lim = 0.9 / tones;
        lift = lim * tanh((lab.x - to_oklab(wide * wide).x) * amp / lim);
    }
    let x = clamp(lab.x + lift, 0.0, 0.999) * tones;
    let i = floor(x);
    let st = lab_step(uv, lab);
    let w = max(st.x * (1.0 + amp) * tones, 1e-4) * 0.75;
    let q = (i + smoothstep(0.5 - w, 0.5 + w, x - i)) / tones;
    let cs = 0.035;
    // a colourist's push: shadows lean cool, lights lean warm, so greys become inks too
    let mood = clamp(f_param(5u), 0.0, 1.0);
    let push = mix(vec2<f32>(-0.012, -0.075), vec2<f32>(0.018, 0.06), smoothstep(0.25, 0.8, lab.x)) * mood;
    let y = (lab.yz * sat + push) / cs;
    let yi = floor(y);
    let wy = max(st.yz * sat / cs, vec2<f32>(1e-4)) * 0.75;
    let ab = (yi + smoothstep(vec2<f32>(0.5) - wy, vec2<f32>(0.5) + wy, y - yi)) * cs;
    var col = from_oklab(vec3<f32>(q, ab)) * smoothstep(0.5 - w, 0.5 + w, x - 0.5);

    if (line > 0.0) {
        let luv = uv + wob(uv * res / 90.0, d + 11.0) * wobble * 2.0 / res;
        let h = sample_feedback(luv).a;
        let e = -(h + mix(0.008, -0.006, line)) * 140.0;
        let ln = smoothstep(0.25, 0.75, e);
        let ink = c_param(0u).rgb;
        col = mix(col, ink * ink, ln);
    }
    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(10u)), uv, 0.004);
        if (u32(f_param(11u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
