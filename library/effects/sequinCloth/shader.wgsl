// sequinCloth — footage sewn in rows of overlapping sequins that glint as a light turns.
// Library footage effect, a fork of `embroider`. Audio: drive `sparkle`.
//
// Memory (the parent's): rgb = the flattened picture, a = which of eight directions the rows
// run here, counted from the `angle` dial (`follow`, `patches` as in `embroider`).
// `effect()` lays rows of discs along that direction, every other row shifted half a step.
// Along a row each sequin lies over the one before it (`overlap` 0 = discs side by side,
// 1 = fish scales). A sequin is one colour: the picture at its middle, on the floss palette.
// It is a flat, slightly cupped mirror with its own tilt: how far the tilts stray from the
// row's lean is `scatter` (0 = a whole patch flashes at once, 1 = glitter). A light circles
// (`turn`, integrated); a sequin flashes when its tilt meets it (`sparkle` = how bright,
// `gloss` = how tight the flash). `body` is how much of the sequin's own colour shows between
// flashes (0 = the picture exists only as glints). Dark tones are left as bare cloth
// (`blacks`, `cloth`). `decay` (retention per second = decay^4) lets the picture before linger.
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
fn drawing(t: f32) -> f32 { return floor(t * clamp(f_param(16u), 1.0, 60.0)); }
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


const DIRS: f32 = 8.0;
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
    let simp = clamp(f_param(11u), 0.0, 1.0);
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
        let follow = clamp(f_param(8u), 0.0, 1.0);
        let base = f_param(9u) * PI;
        let wide = flow_at(uv, 26.0);
        var del = atan2(wide.y, wide.x) - base;
        del = del - floor(del / PI + 0.5) * PI;                     // -pi/2..pi/2 from `angle`
        // calm areas take a direction from a slow patchwork, so they are stitched too
        if (wide.z < 0.2) { del = (hash22(floor(uv * res / clamp(f_param(10u), 30.0, 400.0))).x - 0.5) * PI; }
        var idx = del * follow / PI * DIRS;                         // -4..4
        idx = idx - floor(idx / DIRS) * DIRS;                       // 0..8
        let had = age >= 4u;
        let prev = own.a * DIRS;
        var dd = abs(idx - prev); dd = min(dd, DIRS - dd);
        var q = floor(idx + 0.5); q = q - floor(q / DIRS) * DIRS;
        let dirq = select(q, round(prev), had && (dd < 0.8 || wide.z < 0.2) && follow > 0.0);
        let dec = clamp(f_param(17u), 0.0, 1.0);
        let keep = select(pow(dec, 4.0 / clamp(f_param(16u), 1.0, 60.0)), 0.0, dec <= 0.0 || !had);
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
    let size = clamp(f_param(0u), 4.0, 28.0);
    let overlap = clamp(f_param(1u), 0.0, 1.0);
    let vary = clamp(f_param(2u), 0.0, 1.0);
    let scatter = clamp(f_param(3u), 0.0, 1.0);
    let body = clamp(f_param(4u), 0.0, 1.0);
    let sparkle = clamp(f_param(5u), 0.0, 2.0);
    let gloss = clamp(f_param(6u), 0.0, 1.0);
    let floss = clamp(f_param(12u), 0.0, 1.0);
    let variegate = clamp(f_param(13u), 0.0, 1.0);
    let sat = max(f_param(14u), 0.0);
    let blacks = clamp(f_param(15u), 0.0, 1.0);
    let gain = f_param(18u);
    let map_amount = clamp(f_param(21u), 0.0, 1.0);
    let res = state.resolution.xy;
    let p = uv * res;
    let ft = feedback_texel();
    let lb = layer.layer_box;
    let lo = box_lo() + 5.0 / res;
    let hi = box_hi() - 5.0 / res;

    let k = round(load_feedback(vec2<i32>(floor((uv - lb.xy) / ft))).a * DIRS);
    let ang = f_param(9u) * PI + k * PI / DIRS;
    let tk = vec2<f32>(cos(ang), sin(ang));
    let nk = vec2<f32>(-tk.y, tk.x);
    let pa = dot(p, tk);
    let pb = dot(p, nk);
    let r0 = 0.5 * size;
    let pitch = size * mix(1.0, 0.5, overlap);                    // the step along a row
    let rowp = size * mix(0.96, 0.84, overlap);                   // from row to row
    let row0 = floor(pb / rowp + 0.5);

    // of the sequins that cover this pixel, the one furthest along its row lies on top
    var best = -1e9;
    var b_c = vec3<f32>(0.0);
    var b_d = vec3<f32>(0.0);                                      // offset from its middle, radius
    var b_h = vec4<f32>(0.0);
    for (var dr = -1; dr <= 1; dr++) {
        let row = row0 + f32(dr);
        let off = 0.5 * (row - 2.0 * floor(row * 0.5)) + hash11(k * 7.0 + 3.0);
        let k0 = floor(pa / pitch - off + 0.5);
        for (var dk = -1; dk <= 1; dk++) {
            let kk = k0 + f32(dk);
            let ca = (kk + off) * pitch;
            let cb = row * rowp;
            let pr = ca + 0.37 * cb;
            if (pr <= best) { continue; }
            let h = hash22(vec2<f32>(kk + k * 17.0, row * 3.0 + k * 5.0));
            let rad = r0 * (1.0 - 0.45 * vary * h.x);
            let dv = vec2<f32>(pa - ca, pb - cb);
            if (dot(dv, dv) > rad * rad) { continue; }
            let mid = tk * ca + nk * cb;
            let c = sample_feedback(clamp(mid / res, lo, hi)).rgb;
            // bare cloth where the picture is dark
            if (dot(c, LUMA) + (h.y - 0.5) * 0.06 < blacks * 0.5) { continue; }
            best = pr;
            b_c = c;
            b_d = vec3<f32>(dv, rad);
            b_h = vec4<f32>(h, hash22(vec2<f32>(kk * 5.0 + 91.0, row * 7.0 + k * 3.0 + 13.0)));
        }
    }

    let cl = c_param(0u).rgb;
    var col = cl * cl;
    if (best > -1e8) {
        let lab = floss_of(b_c, floss, sat, (b_h.zw - 0.5) * 2.0 * variegate);
        let tone = lab.x;
        let base = from_oklab(lab);
        let rad = b_d.z;
        let q = b_d.xy / rad;                                      // -1..1 over the disc, along / across the row
        let rr = length(q);
        // the mirror: leaning along its row, strayed by its own tilt, slightly cupped
        let stray = (b_h.xy - 0.5) * 2.0;
        let tilt = mix(vec2<f32>(0.45, 0.0), stray * 0.75, scatter) + q * 0.16;
        let nrm = normalize(vec3<f32>(tk * tilt.x + nk * tilt.y, 1.0));
        let la = i_param(7u) * TAU;
        let lv = normalize(vec3<f32>(cos(la), sin(la), 0.8));
        let hv = normalize(lv + vec3<f32>(0.0, 0.0, 1.0));
        let glint = pow(max(dot(nrm, hv), 0.0), mix(10.0, 110.0, gloss * gloss)) * mix(0.8, 2.4, gloss);
        let lamb = 0.55 + 0.75 * max(dot(nrm, lv), 0.0);
        // the rim falls away, the hole in the middle is dark
        let edge = 1.0 - smoothstep(rad - 1.2, rad, rr * rad);
        let rim = 1.0 - 0.45 * smoothstep(0.5, 1.0, rr);
        let hole = mix(1.0, smoothstep(0.1, 0.24, rr), smoothstep(3.5, 7.0, rad));
        let lit = base * body * lamb * rim + (base * 1.6 + vec3<f32>(0.3)) * glint * sparkle * (0.2 + 0.8 * tone);
        col = mix(col, lit * hole, edge);
    }

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(19u)), uv, 0.004);
        if (u32(f_param(20u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
