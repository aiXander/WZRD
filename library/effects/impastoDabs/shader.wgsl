// impastoDabs — footage laid down as separate dabs of thick paint, one colour each.
// Library footage effect, a fork of `embroider`. Audio: drive `sheen`.
//
// Memory (the parent's): rgb = the flattened picture, a = which of sixteen directions the form
// runs here, counted from the `angle` dial (`follow`, `patches` as in `embroider`).
// `effect()` puts one dab in every cell of a grid: its middle jittered, its angle the
// direction at its middle plus a stray (`scatter`), its colour the picture at its middle on
// the floss palette (`floss`, `variegate`). A dab is `size` px wide and `aspect` times as
// long (`vary` = how uneven), its ends torn bristle by bristle (`bristle`), lit as a raised
// slab from a light that turns (`relief`, `sheen`, `turn`). Dabs overlap: every pixel takes
// the topmost of the dabs that cover it (a random order, lighter ones a little higher).
// `keep` stops a dab painting over a part of the picture that is another colour, so edges
// survive big dabs. `cover` thins the dabs out (the lightest stay longest); between them the
// wall is dark, or shows the flat picture (`ground`). `boil` re-lays that share of the dabs at
// every drawing. `decay` (retention per second = decay^4) lets the picture before linger.
// The search is 5 x 5 cells, one memory read each: the grid is sized so no dab reaches
// further than that.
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
fn drawing(t: f32) -> f32 { return floor(t * clamp(f_param(21u), 1.0, 60.0)); }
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
    let simp = clamp(f_param(10u), 0.0, 1.0);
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
        let follow = clamp(f_param(7u), 0.0, 1.0);
        let base = f_param(8u) * PI;
        let wide = flow_at(uv, 26.0);
        var del = atan2(wide.y, wide.x) - base;
        del = del - floor(del / PI + 0.5) * PI;                     // -pi/2..pi/2 from `angle`
        // calm areas take a direction from a slow patchwork, so they are stitched too
        if (wide.z < 0.2) { del = (hash22(floor(uv * res / clamp(f_param(9u), 30.0, 400.0))).x - 0.5) * PI; }
        var idx = del * follow / PI * DIRS;                         // -4..4
        idx = idx - floor(idx / DIRS) * DIRS;                       // 0..8
        let had = age >= 4u;
        let prev = own.a * DIRS;
        var dd = abs(idx - prev); dd = min(dd, DIRS - dd);
        var q = floor(idx + 0.5); q = q - floor(q / DIRS) * DIRS;
        let dirq = select(q, round(prev), had && (dd < 0.8 || wide.z < 0.2) && follow > 0.0);
        let dec = clamp(f_param(22u), 0.0, 1.0);
        let keep = select(pow(dec, 4.0 / clamp(f_param(21u), 1.0, 60.0)), 0.0, dec <= 0.0 || !had);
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
    let size = clamp(f_param(0u), 3.0, 40.0);
    let aspect = clamp(f_param(1u), 1.0, 6.0);
    let vary = clamp(f_param(2u), 0.0, 1.0);
    let scatter = clamp(f_param(3u), 0.0, 1.0);
    let cover = clamp(f_param(4u), 0.0, 1.0);
    let bristle = clamp(f_param(5u), 0.0, 1.0);
    let relief = clamp(f_param(6u), 0.0, 1.0);
    let keep = clamp(f_param(11u), 0.0, 1.0);
    let floss = clamp(f_param(12u), 0.0, 1.0);
    let variegate = clamp(f_param(13u), 0.0, 1.0);
    let sat = max(f_param(14u), 0.0);
    let blacks = clamp(f_param(15u), 0.0, 1.0);
    let ground = clamp(f_param(16u), 0.0, 1.0);
    let outline = clamp(f_param(17u), 0.0, 1.0);
    let sheen = clamp(f_param(18u), 0.0, 2.0);
    let boil = clamp(f_param(20u), 0.0, 1.0);
    let gain = f_param(23u);
    let map_amount = clamp(f_param(26u), 0.0, 1.0);
    let res = state.resolution.xy;
    let p = uv * res;
    let ft = feedback_texel();
    let lb = layer.layer_box;
    let lo = box_lo() + 5.0 / res;
    let hi = box_hi() - 5.0 / res;
    let base = f_param(8u) * PI;
    let la = i_param(19u) * TAU;
    let ldir = vec2<f32>(cos(la), sin(la));

    // the grid: one dab per cell, its middle anywhere in the cell. The 5 x 5 search is sure
    // of every dab whose middle is within 2 cells, so the cell is half the longest dab's half
    // length (`size` and `aspect` are the biggest dab; `vary` only makes some smaller).
    let half_w0 = 0.5 * size;
    let longest = half_w0 * (aspect + 0.3);
    let cell = max(size * 0.7, longest * 0.5);
    let c0 = floor(p / cell);
    let own = sample_feedback(uv).rgb;
    let epoch = drawing(state.time);
    let nb = max(2.0, floor(size / 1.3));                          // bristles across a dab
    let tol = 0.045 / max(keep * keep, 0.002);                    // how far a dab's colour may be from the picture under it

    var best = -1.0;
    var b_col = vec3<f32>(0.0);
    var b_t = vec2<f32>(1.0, 0.0);
    var b_l = vec4<f32>(0.0);                                      // lu, lv, end, half_w
    var b_h = vec4<f32>(0.0);
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let c = c0 + vec2<f32>(f32(i), f32(j));
            // boil: this share of the dabs is laid anew at every drawing
            let ep = floor(epoch * boil * boil + fract(dot(c, vec2<f32>(0.7548777, 0.5698403))));
            let ew = ep - floor(ep / 4096.0) * 4096.0;             // wrapped: hours in, the seed stays exact
            let cs = c + vec2<f32>(ew * 37.0, ew * 91.0);
            let h1 = blue_noise(cs);                               // xy middle, z angle, w width
            let mid = (c + h1.xy) * cell;
            let d = p - mid;
            if (dot(d, d) > longest * longest) { continue; }
            let muv = clamp(mid / res, lo, hi);
            let s = load_feedback(vec2<i32>(floor((muv - lb.xy) / ft)));
            let ang = base + round(s.a * DIRS) * PI / DIRS + (h1.z - 0.5) * scatter * 1.8;
            let t = vec2<f32>(cos(ang), sin(ang));
            let lu = dot(d, t);
            let lv = dot(d, vec2<f32>(-t.y, t.x));
            let half_w = half_w0 * (1.0 - 0.4 * vary * h1.w);
            if (abs(lv) > half_w) { continue; }
            let h2 = blue_noise(cs + vec2<f32>(23.0, 41.0));       // x length, y cover, zw colour stray
            let half_l = half_w0 * aspect * (1.0 - 0.6 * vary * h2.x);
            // the ends: a little rounded, and torn bristle by bristle
            let vb = lv / half_w;
            let bi = floor((vb * 0.5 + 0.5) * nb);
            let hb = blue_noise(vec2<f32>(bi + h1.x * 61.0, h1.y * 59.0 + 7.0 * sign(lu)));
            let end = half_l * (1.0 - 0.4 * bristle * hb.x * hb.x) * sqrt(1.0 - 0.3 * vb * vb) + half_w * 0.3;
            if (abs(lu) > end) { continue; }
            let tone = dot(s.rgb, LUMA);
            // cover: dabs drop out, the lightest last; blacks: the dark is left unpainted
            if (h2.y > cover + (1.0 - cover) * (tone * tone * 1.6 - 0.25)) { continue; }
            if (tone + (h1.w - 0.5) * 0.06 < blacks * 0.5) { continue; }
            let dc = s.rgb - own;
            if (dot(dc, dc) > tol * tol) { continue; }
            let pr = blue_noise(cs + vec2<f32>(5.0, 53.0)).x + h1.z * 0.003 + tone * 0.35;
            if (pr > best) {
                best = pr;
                b_col = s.rgb;
                b_t = t;
                b_l = vec4<f32>(lu, lv, end, half_w);
                b_h = vec4<f32>(h2.z, h2.w, hb.y, hb.z);
            }
        }
    }

    var col = own * own * ground * ground;
    if (best >= 0.0) {
        let lu = b_l.x; let lv = b_l.y; let end = b_l.z; let half_w = b_l.w;
        let stray = (vec2<f32>(b_h.x, b_h.y) - 0.5) * 2.0 * variegate;
        let lab = floss_of(b_col, floss, sat, stray);
        let tone = lab.x;
        col = from_oklab(lab);
        // bristle streaks along the dab
        col *= 1.0 + bristle * (b_h.z - 0.5) * 0.9;
        // a raised slab: the rim facing the light is lit, the far rim in shadow
        let du = end - abs(lu);
        let dv = half_w - abs(lv);
        let nb_ = vec2<f32>(-b_t.y, b_t.x);
        let outw = select(nb_ * sign(lv), b_t * sign(lu), du < dv);
        let rim = 1.0 - smoothstep(0.0, max(1.3, half_w * 0.5), min(du, dv));
        col *= max(1.0 + relief * 1.1 * rim * dot(outw, ldir), 0.0);
        // wet paint: bristles that lie across the light shine, in a band that slides along
        let across = abs(dot(b_t, ldir));
        let spec = pow(max(1.0 - abs(across * 1.6 - 0.5 - lu / end * 0.4), 0.0), 3.0) * (0.35 + 0.65 * b_h.z);
        col += (col * 1.6 + vec3<f32>(0.25)) * spec * sheen * (0.3 + 0.7 * tone);
    }

    // outline: where the picture has an edge, a thin drawn line
    if (outline > 0.0) {
        let fl = flow_at(uv, 4.0);
        let nn = vec2<f32>(-fl.y, fl.x);
        let r1 = 1.1; let r2 = 2.6;
        let l0 = dot(own, LUMA);
        let a1 = dot(sample_feedback(clamp(uv + nn * r1 / res, lo, hi)).rgb + sample_feedback(clamp(uv - nn * r1 / res, lo, hi)).rgb, LUMA);
        let a2 = dot(sample_feedback(clamp(uv + nn * r2 / res, lo, hi)).rgb + sample_feedback(clamp(uv - nn * r2 / res, lo, hi)).rgb, LUMA);
        let dog = (0.4 * l0 + 0.3 * a1) - 0.985 * (0.2 * l0 + 0.2 * a1 + 0.2 * a2);
        let e = -(dog + mix(0.02, 0.0, outline)) * 110.0;
        let ln = smoothstep(0.25, 0.75, e);
        let oc = c_param(0u).rgb;
        col = mix(col, oc * oc, ln);
    }

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(24u)), uv, 0.004);
        if (u32(f_param(25u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
