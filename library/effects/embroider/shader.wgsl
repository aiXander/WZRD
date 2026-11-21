// embroider — footage stitched in silk: rows of satin stitches laid along the form.
// Library footage effect. Audio: drive `sheen`.
//
// Memory: rgb = the flattened picture, a = which of eight directions the stitches run here,
// counted from the `angle` dial (from a wide tensor, turning only when the form clearly has;
// calm areas take theirs from a patchwork of `patches` px; `follow` 0 lays every stitch at
// `angle`). `effect()` lays rows of thread along that direction, cuts each row into stitches
// (`length`, uneven by `vary`), and gives every stitch one thread colour: the picture at its
// middle, on a floss palette in Oklab (`floss` = how many colours, `variegate` = how much
// each stitch strays from its neighbours, `detail` = how much the colour may still change
// along one stitch). A stitch is lit as a round strand that dips into the cloth at both ends
// (`relief`), with a silk sheen that depends on how the thread lies to a light that turns
// (`turn`, integrated), so patches flash in turn. Edges of the picture are back-stitched in
// their own thread (`outline`). Dark tones are left as bare cloth (`blacks`, `cloth`).
// `decay` (retention per second = decay⁴) lets the picture before linger in the thread.
// How it sees the picture (shared by the Style worlds effects). `blur_source` hands the
// engine the clip's structure tensor, so one blurred read gives the smoothed tensor: which way
// the form runs at this spot, and how strongly. The memory (half resolution, four steps a
// frame; `feedback_age() % 4` is the step) then runs a flow-aligned bilateral filter: across
// the form from the clip, along it, across, along. What is alike merges into flat shapes and
// edges stay cut where the picture cuts them (`simplify` = the filter's reach). The picture
// is redone `fps` times a second and held in between (every step returns its own texel).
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
    let simp = clamp(f_param(7u), 0.0, 1.0);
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
        let follow = clamp(f_param(4u), 0.0, 1.0);
        let base = f_param(5u) * PI;
        let wide = flow_at(uv, 26.0);
        var del = atan2(wide.y, wide.x) - base;
        del = del - floor(del / PI + 0.5) * PI;                     // -pi/2..pi/2 from `angle`
        // calm areas take a direction from a slow patchwork, so they are stitched too
        if (wide.z < 0.2) { del = (hash22(floor(uv * res / clamp(f_param(6u), 30.0, 400.0))).x - 0.5) * PI; }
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
    let thread = clamp(f_param(0u), 2.0, 24.0);
    let length_ = clamp(f_param(1u), 2.0, 30.0);
    let vary = clamp(f_param(2u), 0.0, 1.0);
    let relief = clamp(f_param(3u), 0.0, 1.0);
    let detail = clamp(f_param(8u), 0.0, 1.0);
    let floss = clamp(f_param(9u), 0.0, 1.0);
    let variegate = clamp(f_param(10u), 0.0, 1.0);
    let sat = max(f_param(11u), 0.0);
    let blacks = clamp(f_param(12u), 0.0, 1.0);
    let outline = clamp(f_param(13u), 0.0, 1.0);
    let sheen = clamp(f_param(14u), 0.0, 2.0);
    let gain = f_param(18u);
    let map_amount = clamp(f_param(21u), 0.0, 1.0);
    let res = state.resolution.xy;
    let p = uv * res;
    let ft = feedback_texel();
    let lb = layer.layer_box;
    let lo = box_lo() + 5.0 / res;
    let hi = box_hi() - 5.0 / res;

    let k = round(load_feedback(vec2<i32>(floor((uv - lb.xy) / ft))).a * DIRS);
    let ang = f_param(5u) * PI + k * PI / DIRS;
    let tk = vec2<f32>(cos(ang), sin(ang));
    let nk = vec2<f32>(-tk.y, tk.x);
    // rows of thread; each row is cut into stitches of uneven length, staggered row to row
    let s = dot(p, nk) / thread;
    let row = floor(s);
    let f = s - row - 0.5;                                        // -0.5..0.5 across the thread
    let seglen = thread * length_ * (1.0 + vary * (hash11(row * 7.3 + k * 13.0) - 0.5));
    let u = dot(p, tk) / seglen + hash11(row * 1.7 + k * 29.0) * 31.0;
    let seg = floor(u);
    let fu = u - seg;                                             // 0..1 along the stitch
    let hs = hash22(vec2<f32>(seg, row * 3.0 + k));
    // one stitch is one thread colour: the picture at the stitch's middle (`detail` lets it
    // follow the picture along the stitch instead, as a variegated thread would)
    let pc = p - tk * (fu - 0.5) * seglen * (1.0 - detail) - nk * f * thread;
    let c = sample_feedback(clamp(pc / res, lo, hi)).rgb;
    let lab = floss_of(c, floss, sat, (hs - 0.5) * 2.0 * variegate);
    let tone = lab.x;
    var col = from_oklab(lab);

    // the thread as a strand: round across, dipping into the cloth at both ends
    let round_ = sqrt(max(1.0 - 4.0 * f * f, 0.0));
    let dip = sin(PI * fu);
    let ew = 1.6 / seglen;
    let ends = smoothstep(0.0, ew, fu) * smoothstep(1.0, 1.0 - ew, fu);
    let twist = 0.9 + 0.1 * sin((dot(p, tk) * 0.9 + f * 6.0) * 2.2 / max(thread * 0.25, 1.0));
    let strand = (0.35 + 0.65 * round_) * (0.62 + 0.38 * pow(dip, 0.5)) * twist;
    let width = smoothstep(0.5, 0.5 - 1.2 / thread, abs(f));
    // relief 0 = flat floss with no gaps, 1 = deep round strands
    let lit = mix(0.85, strand * width * ends, relief * mix(0.55, 1.0, relief));
    // silk sheen: a strand shines where it lies across the light, in a band that slides along it
    let la = i_param(15u) * 6.2831853;
    let ldir = vec2<f32>(cos(la), sin(la));
    let across = abs(dot(tk, ldir));                              // 0 = thread lies across the light
    let slope = cos(PI * fu) * 0.9;                               // the stitch arcs over the cloth
    let spec = pow(max(1.0 - abs(across * 1.6 - 0.5 - slope * 0.45), 0.0), 6.0) * round_ * round_;
    col = col * lit + (col * 1.6 + vec3<f32>(0.25)) * spec * sheen * (0.3 + 0.7 * tone) * width * ends;
    // bare cloth where the picture is dark
    let sewn = smoothstep(blacks * 0.5 - 0.02, blacks * 0.5 + 0.02, tone + (hs.x - 0.5) * 0.06);
    let cl = c_param(1u).rgb;
    let weave = 0.75 + 0.25 * sin(p.x * PI / 1.5) * sin(p.y * PI / 1.5);
    col = mix(cl * cl * weave, col, sewn);

    // outline: where the picture has an edge, a line of back stitches in its own thread
    if (outline > 0.0) {
        let fl = flow_at(uv, 4.0);
        let nn = vec2<f32>(-fl.y, fl.x);
        let r1 = 0.45 * thread; let r2 = 1.1 * thread;                // the line is about a thread wide
        let l0 = dot(sample_feedback(uv).rgb, LUMA);
        let a1 = dot(sample_feedback(clamp(uv + nn * r1 / res, lo, hi)).rgb + sample_feedback(clamp(uv - nn * r1 / res, lo, hi)).rgb, LUMA);
        let a2 = dot(sample_feedback(clamp(uv + nn * r2 / res, lo, hi)).rgb + sample_feedback(clamp(uv - nn * r2 / res, lo, hi)).rgb, LUMA);
        let dog = (0.4 * l0 + 0.3 * a1) - 0.985 * (0.2 * l0 + 0.2 * a1 + 0.2 * a2);
        let e = -(dog + mix(0.02, 0.0, outline)) * 110.0;
        let ln = smoothstep(0.25, 0.75, e);
        // cut into stitches along the edge
        let ul = dot(p, fl.xy) / (thread * 3.0);
        let fl_ = ul - floor(ul);
        let back = smoothstep(0.0, 0.12, fl_) * smoothstep(1.0, 0.88, fl_);
        let oc = c_param(0u).rgb;
        let shade = 0.55 + 0.45 * sin(PI * fl_);
        col = mix(col, oc * oc * shade * back, ln);
    }

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(19u)), uv, 0.004);
        if (u32(f_param(20u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
