// looseThreads — footage as loose, glowing snips of thread that travel along its forms.
// Library footage effect, a fork of `embroider`. Audio: drive `glow`.
//
// Memory (the parent's): rgb = the flattened picture, a = which of sixteen directions the form
// runs here, counted from the `angle` dial (`follow`, `patches` as in `embroider`).
// `effect()` drops one snip of thread in every cell of a grid: `size` px thick, `aspect`
// times as long (`vary` = how uneven), its angle the direction where it starts plus a stray
// (`scatter`), its colour the picture where it starts, on the floss palette. A snip lives
// for a while: it fades in, slides along its own direction (`travel` = how far, in its own
// lengths) and fades out, then another starts somewhere else in the cell. `drift` is how
// many lives a second (integrated; negative runs them backwards). Snips are light, not
// paint: where they cross they add up, each with a soft halo (`glow`), and the sum rolls off
// toward white. `cover` is how many cells hold a snip (the lightest stay longest); under
// them the flat picture shows faintly (`ground`), the dark is left empty (`blacks`).
// `decay` (retention per second = decay^4) lets the picture before linger.
// The search is 5 x 5 cells, one memory read each: the grid is sized so no snip, at the end
// of its travel, reaches further than that.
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
fn drawing(t: f32) -> f32 { return floor(t * clamp(f_param(17u), 1.0, 60.0)); }
// The structure tensor of the clip (Sobel on the perceptual colour): the engine blurs
// this, so one blurred read gives the smoothed tensor = the local direction of form.
fn blur_source(uv: vec2<f32>) -> vec4<f32> {
    let px = 1.0 / state.resolution.xy;
    let gx = src(uv + vec2<f32>(px.x, 0.0)) - src(uv - vec2<f32>(px.x, 0.0));
    let gy = src(uv + vec2<f32>(0.0, px.y)) - src(uv - vec2<f32>(0.0, px.y));
    return vec4<f32>(dot(gx, gx), dot(gy, gy), dot(gx, gy), 1.0);
}
// xy = the tangent (along the form, in pixels), z = how directional the spot is (0..1)
fn flow_at(uv: vec2<f32>, blur_px: f32) -> vec3<f32> {
    let g = sample_image_blur(uv, blur_px / state.resolution.y).xyz;
    let dd = sqrt((g.x - g.y) * (g.x - g.y) + 4.0 * g.z * g.z);
    let l1 = 0.5 * (g.x + g.y + dd);
    let l2 = 0.5 * (g.x + g.y - dd);
    var t = select(vec2<f32>(l1 - g.x, -g.z), vec2<f32>(-g.z, l1 - g.y), g.x > g.y);
    let n = length(t);
    t = select(vec2<f32>(0.0, 1.0), t / max(n, 1e-12), n > 1e-9);
    return vec3<f32>(t, select(0.0, (l1 - l2) / (l1 + l2), l1 + l2 > 1e-8));
}


const DIRS: f32 = 16.0;
const PI: f32 = 3.14159265;
fn update(uv: vec2<f32>) -> vec4<f32> {
    let res = state.resolution.xy;
    let ft = feedback_texel();
    let lb = layer.layer_box;
    let me = vec2<i32>(floor((uv - lb.xy) / ft));
    let age = feedback_age();
    let stage = age % 4u;
    let d = drawing(state.time);
    let own = load_feedback(me);
    if (age >= 4u && d == drawing(state.time - state.dt)) { return own; }
    let fl = flow_at(uv, 5.0);
    let t = fl.xy;
    let n = vec2<f32>(-t.y, t.x);
    // simplify: how far alike colours merge (the filter's reach in space and in colour).
    // 0 = the reach of one texel, the source as it is; 1 = a few big shapes.
    let simp = clamp(f_param(12u), 0.0, 1.0);
    let sr = mix(0.04, 0.3, simp);
    let inv_sr = 1.0 / (2.0 * sr * sr);
    if (stage == 0u) {
        let c0 = src(uv);
        let s0 = mix(0.9, 5.0, simp);
        var acc = vec3<f32>(0.0); var ws = 0.0;
        for (var k = -4; k <= 4; k++) {
            let x = f32(k) * 1.5;
            let c = src(uv + n * x / res);
            let dc = c - c0;
            let w = exp(-x * x / (2.0 * s0 * s0)) * exp(-dot(dc, dc) * inv_sr);
            acc += c * w; ws += w;
        }
        // the stitch direction: one of eight steps away from `angle`, turning only when the
        // form clearly has. `follow` scales how far the form may pull it from `angle`.
        let follow = clamp(f_param(9u), 0.0, 1.0);
        let base = f_param(10u) * PI;
        let wide = flow_at(uv, 26.0);
        var del = atan2(wide.y, wide.x) - base;
        del = del - floor(del / PI + 0.5) * PI;                     // -pi/2..pi/2 from `angle`
        // calm areas take a direction from a slow patchwork, so they are stitched too
        if (wide.z < 0.2) { del = (hash22(floor(uv * res / clamp(f_param(11u), 30.0, 400.0))).x - 0.5) * PI; }
        var idx = del * follow / PI * DIRS;                         // -4..4
        idx = idx - floor(idx / DIRS) * DIRS;                       // 0..8
        let had = age >= 4u;
        let prev = own.a * DIRS;
        var dd = abs(idx - prev); dd = min(dd, DIRS - dd);
        var q = floor(idx + 0.5); q = q - floor(q / DIRS) * DIRS;
        let dirq = select(q, round(prev), had && (dd < 0.8 || wide.z < 0.2) && follow > 0.0);
        let dec = clamp(f_param(18u), 0.0, 1.0);
        let keep = select(pow(dec, 4.0 / clamp(f_param(17u), 1.0, 60.0)), 0.0, dec <= 0.0 || !had);
        return vec4<f32>(mix(acc / ws, own.rgb, keep), dirq / DIRS);
    }
    let dir = select(t, n, stage == 2u);
    let s1 = mix(0.45, 3.4, simp);
    let reach = mix(1.0, 1.8, smoothstep(0.5, 1.0, simp));
    var acc = vec3<f32>(0.0); var ws = 0.0;
    for (var k = -4; k <= 4; k++) {
        let x = f32(k);
        let s = sample_feedback(uv + dir * x * reach * ft);
        let dc = s.rgb - own.rgb;
        let w = exp(-x * x / (2.0 * s1 * s1)) * exp(-dot(dc, dc) * inv_sr);
        acc += s.rgb * w; ws += w;
    }
    return vec4<f32>(acc / ws, own.a);
}
fn hash11(x: f32) -> f32 { return hash22(vec2<f32>(x, x * 0.37 + 11.0)).x; }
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

// one thread colour from the picture's colour: a floss palette (lightness steps, colour on
// a lattice), strayed a little per stitch
fn floss_of(c: vec3<f32>, floss: f32, sat: f32, stray: vec2<f32>) -> vec3<f32> {
    var lab = to_oklab(c * c);
    let steps = floor(mix(4.0, 18.0, floss));
    let cs = mix(0.07, 0.014, floss);
    lab = vec3<f32>(lab.x + stray.x * 0.09, lab.yz * sat + vec2<f32>(stray.y, -stray.y) * 0.02);
    return vec3<f32>(floor(lab.x * steps + 0.5) / steps, floor(lab.yz / cs + 0.5) * cs);
}


fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let size = clamp(f_param(0u), 2.0, 24.0);
    let aspect = clamp(f_param(1u), 1.0, 8.0);
    let vary = clamp(f_param(2u), 0.0, 1.0);
    let scatter = clamp(f_param(3u), 0.0, 1.0);
    let cover = clamp(f_param(4u), 0.0, 1.0);
    let travel = clamp(f_param(6u), 0.0, 2.0);
    let glow = clamp(f_param(7u), 0.0, 1.0);
    let ground = clamp(f_param(8u), 0.0, 1.0);
    let floss = clamp(f_param(13u), 0.0, 1.0);
    let variegate = clamp(f_param(14u), 0.0, 1.0);
    let sat = max(f_param(15u), 0.0);
    let blacks = clamp(f_param(16u), 0.0, 1.0);
    let gain = f_param(19u);
    let map_amount = clamp(f_param(22u), 0.0, 1.0);
    let res = state.resolution.xy;
    let p = uv * res;
    let ft = feedback_texel();
    let lb = layer.layer_box;
    let lo = box_lo() + 5.0 / res;
    let hi = box_hi() - 5.0 / res;
    let base = f_param(10u) * PI;
    let clock = i_param(5u);

    // the grid: one snip per cell, starting anywhere in it. The 5 x 5 search is sure of
    // every snip whose start is within 2 cells, so a cell is half of the furthest a snip
    // reaches from its start: half its travel, half its length, and most of its halo.
    let half_w0 = 0.5 * size;
    let half_l0 = half_w0 * aspect;
    let slide = travel * half_l0;                                  // half the travel, in px
    let reach = half_l0 + slide + half_w0 * (1.0 + 2.0 * glow);
    let cell = max(size * 0.8, reach * 0.5);
    let c0 = floor(p / cell);

    var sum = vec3<f32>(0.0);
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let c = c0 + vec2<f32>(f32(i), f32(j));
            // its life: 0 at the start, 1 at the end, then the next one, somewhere else
            let lf = clock * (0.6 + 0.8 * fract(dot(c, vec2<f32>(0.3247180, 0.5698403)))) + fract(dot(c, vec2<f32>(0.7548777, 0.5698403)));
            let ep = floor(lf);
            let life = lf - ep;
            let ew = ep - floor(ep / 4096.0) * 4096.0;             // wrapped: hours in, the seed stays exact
            let cs = c + vec2<f32>(ew * 37.0, ew * 91.0);
            let h1 = blue_noise(cs);                               // xy start, z angle, w thickness
            let start = (c + h1.xy) * cell;
            let d0 = p - start;
            if (dot(d0, d0) > reach * reach) { continue; }
            let suv = clamp(start / res, lo, hi);
            let s = load_feedback(vec2<i32>(floor((suv - lb.xy) / ft)));
            let tone = dot(s.rgb, LUMA);
            let h2 = blue_noise(cs + vec2<f32>(23.0, 41.0));       // x length, y cover, zw colour stray
            // cover: snips drop out, the lightest last; blacks: the dark is left empty
            if (h2.y > cover + (1.0 - cover) * (tone * tone * 1.6 - 0.25)) { continue; }
            if (tone + (h1.w - 0.5) * 0.06 < blacks * 0.5) { continue; }
            let ang = base + round(s.a * DIRS) * PI / DIRS + (h1.z - 0.5) * scatter * 2.4;
            let t = vec2<f32>(cos(ang), sin(ang));
            let d = d0 - t * (life * 2.0 - 1.0) * slide;
            let half_w = half_w0 * (1.0 - 0.5 * vary * h1.w);
            let half_l = half_l0 * (1.0 - 0.6 * vary * h2.x);
            // distance from the snip, in its own thickness: 1 = its edge
            let lu = max(abs(dot(d, t)) - half_l + half_w, 0.0);
            let lv = dot(d, vec2<f32>(-t.y, t.x));
            let dist = length(vec2<f32>(lu, lv)) / half_w;
            let core = (1.0 - smoothstep(0.7, 1.0, dist)) * (0.55 + 0.45 * sqrt(max(1.0 - dist * dist, 0.0)));
            let aura = exp(-dist * dist / (0.5 + 4.0 * glow)) * glow * 0.45;
            let fade = pow(sin(PI * life), 0.7);
            let amount = (core + aura) * fade;
            if (amount < 0.004) { continue; }
            let lab = floss_of(s.rgb, floss, sat, (h2.zw - 0.5) * 2.0 * variegate);
            sum += from_oklab(lab) * amount;
        }
    }
    // the sum of the light rolls off toward white instead of clipping
    let own = sample_feedback(uv).rgb;
    var col = vec3<f32>(1.0) - exp(-sum * 1.25);
    col += own * own * ground * ground;

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(20u)), uv, 0.004);
        if (u32(f_param(21u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
