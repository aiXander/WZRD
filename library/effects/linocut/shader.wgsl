// linocut — footage as a relief print: carved gouges, key lines, flat ink.
// Library footage effect. Audio: drive `cut`.
//
// Memory: r = the flattened tone, g = flow-based DoG lines, b = which of six directions the
// gouge runs here (from a wide tensor; it only turns when the form clearly has, so patches
// hold their direction like a carver's hand), a = how directional the spot is. `effect()`
// carves against a cut level (`cut`): lighter than it the block is cleared to paper, darker
// it stays ink, and only a band around it (`hatch` wide) is worked in rows of pointed gouges
// along that direction. `detail` moves the cut from one level for the whole picture toward
// the tone of the surroundings, so every wall and doorway is carved by its own light and
// dark. The key line is always ink; the light side of an edge in the dark is cut as a fine
// white line. An optional second block prints a flat colour under the darker half.
// `decay` (retention per second = decay⁴) lets the tone of the drawing before linger.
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


const DIRS: f32 = 6.0;
fn flow(uv: vec2<f32>) -> vec3<f32> { return flow_at(uv, 5.0); }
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
    let fl = flow(uv);
    let t = fl.xy;
    let n = vec2<f32>(-t.y, t.x);
    // simplify: how far alike tones merge (the filter's reach in space and in tone).
    // 0 = the reach of one texel, the source as it is; 1 = a few big shapes.
    let simp = clamp(f_param(0u), 0.0, 1.0);
    let sr = mix(0.04, 0.3, simp);
    let inv_sr = 1.0 / (2.0 * sr * sr);
    if (stage == 0u) {
        let l0 = dot(src(uv), LUMA);
        var acc = 0.0; var ws = 0.0;
        var le = 0.0; var we = 0.0; var lr = 0.0; var wr = 0.0;
        for (var k = -4; k <= 4; k++) {
            let x = f32(k) * 1.5;
            let l = dot(src(uv + n * x / res), LUMA);
            let s0 = mix(0.9, 5.0, simp);
            let w = exp(-x * x / (2.0 * s0 * s0)) * exp(-(l - l0) * (l - l0) * inv_sr);
            acc += l * w; ws += w;
            let a = exp(-x * x / (2.0 * 1.3 * 1.3)); let b = exp(-x * x / (2.0 * 2.08 * 2.08));
            le += l * a; we += a; lr += l * b; wr += b;
        }
        // which way the gouge runs here: one of six directions, and it only turns when the form clearly has
        let wide = flow_at(uv, 22.0);
        var ang = atan2(wide.y, wide.x);
        ang = ang - floor(ang / 3.14159265) * 3.14159265;           // 0..pi
        var idx = ang / 3.14159265 * DIRS;
        let had = age >= 4u;
        let prev = own.b * DIRS;
        var dd = abs(idx - prev); dd = min(dd, DIRS - dd);
        let aniso = wide.z;
        var keep_dir = had && (dd < 0.8 || aniso < 0.25);
        var q = floor(idx + 0.5); q = q - floor(q / DIRS) * DIRS;
        if (!had && aniso < 0.25) { q = 0.0; }
        let dirq = select(q, round(prev), keep_dir);
        let dec = clamp(f_param(7u), 0.0, 1.0);
        let keep = select(pow(dec, 4.0 / clamp(f_param(4u), 1.0, 60.0)), 0.0, dec <= 0.0 || !had);
        return vec4<f32>(mix(acc / ws, own.r, keep), le / we - 0.985 * lr / wr, dirq / DIRS, aniso);
    }
    let dir = select(t, n, stage == 2u);
    var acc = 0.0; var ws = 0.0; var la = 0.0; var wl = 0.0;
    let s1 = mix(0.45, 3.4, simp);
    let reach = mix(1.0, 1.8, smoothstep(0.5, 1.0, simp));
    for (var k = -4; k <= 4; k++) {
        let x = f32(k);
        let s = sample_feedback(uv + dir * x * reach * ft);
        let w = exp(-x * x / (2.0 * s1 * s1)) * exp(-(s.r - own.r) * (s.r - own.r) * inv_sr);
        acc += s.r * w; ws += w;
        let g = exp(-x * x / 10.0);
        la += s.g * g; wl += g;
    }
    return vec4<f32>(acc / ws, select(la / wl, own.g, stage == 2u), own.b, own.a);
}

fn hash11(x: f32) -> f32 { return hash22(vec2<f32>(x, x * 0.37 + 11.0)).x; }

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let spacing = clamp(f_param(1u), 4.0, 40.0);
    let cut = clamp(f_param(2u), 0.0, 1.0);
    let line = clamp(f_param(3u), 0.0, 1.0);
    let block = clamp(f_param(5u), 0.0, 1.0);
    let grain = clamp(f_param(6u), 0.0, 1.0);
    let gain = f_param(8u);
    let map_amount = clamp(f_param(13u), 0.0, 1.0);
    let res = state.resolution.xy;
    let p = uv * res;
    let ft = feedback_texel();
    let lb = layer.layer_box;

    let m = sample_feedback(uv);
    let near = load_feedback(vec2<i32>(floor((uv - lb.xy) / ft)));
    // tone: 0 = left as ink, 1 = carved away
    // the cut: darker than it the block is left as ink, lighter it is cleared to paper. Only
    // a band around it (`hatch` wide) is worked in gouges, so the shapes themselves are what
    // the print shows. hatch 1 = gouges everywhere.
    // detail moves the cut from one level for the whole picture (0) toward the tone of the
    // surroundings (1) and steepens it, so every wall and doorway is carved by its own light
    // and dark instead of falling wholly on one side.
    let detail = clamp(f_param(9u), 0.0, 1.0);
    let hatch = clamp(f_param(10u), 0.0, 1.0);
    let level = mix(0.72, 0.28, cut);
    var at = level;
    if (detail > 0.0) { at = mix(level, sample_feedback_blur(uv, 0.025).r, detail * 0.85); }
    let half = mix(0.03, 0.5, hatch);
    let tone = smoothstep(-half, half, (clamp(m.r, 0.0, 1.0) - at) * (1.0 + detail * 5.0));

    // gouges: rows of pointed cuts along one of six directions, as wide as the tone
    let k = round(near.b * DIRS);
    let ang = k * 3.14159265 / DIRS;
    let tk = vec2<f32>(cos(ang), sin(ang));
    let nk = vec2<f32>(-tk.y, tk.x);
    let sway = wob(p / (spacing * 14.0), k * 3.0);
    let s = dot(p, nk) / spacing + sway.x * 0.9;
    let row = floor(s);
    let f = abs(s - row - 0.5);
    let len = 5.0 + 9.0 * hash11(row * 3.1 + k * 17.0);
    let u = dot(p, tk) / (spacing * len) + hash11(row + k * 31.0) * 50.0 + sway.y * 0.3;
    let seg = floor(u);
    let fu = u - seg;
    let hs = hash22(vec2<f32>(seg, row + k * 57.0));
    let taper = pow(sin(3.14159265 * fu), 0.45);
    let rough = (blue_noise(p).x - 0.5) * 0.08;
    let hw = 0.56 * tone * taper * (0.75 + 0.5 * hs.x) * step(hs.y, 0.35 + tone) + rough * tone;
    let gouge = smoothstep(-0.6, 0.6, (hw - f) * spacing);
    var paper = max(gouge, smoothstep(0.82, 0.9, tone));
    paper *= smoothstep(0.1, 0.16, tone);

    // key line: the drawing itself, always ink
    let h = m.g;
    let e = -(h + mix(0.01, -0.006, line)) * 140.0;
    let key = smoothstep(0.25, 0.75, e) * step(0.001, line);
    paper *= 1.0 - key;
    // and its light side, cut as a fine white line where the block is left dark
    let cutline = smoothstep(0.4, 0.6, (h - mix(0.016, 0.003, line)) * 140.0) * step(0.001, line);
    paper = max(paper, cutline * (1.0 - smoothstep(0.35, 0.7, tone)));

    // the print: paper where carved, a flat second block under the mid tones, ink elsewhere
    let pc = c_param(0u).rgb; let ic = c_param(1u).rgb; let bc = c_param(2u).rgb;
    let under = mix(pc * pc, bc * bc, block * (1.0 - smoothstep(0.52, 0.56, m.r)));
    // ink is never even: thin patches let the block under it through
    let salt = smoothstep(0.93, 1.0, blue_noise(p + vec2<f32>(19.0, 7.0)).y) * grain;
    var col = mix(mix(ic * ic, under, salt * 0.6), under, paper);
    col *= 1.0 - 0.12 * grain * (blue_noise(p + vec2<f32>(5.0, 3.0)).z - 0.5) * 2.0;

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(11u)), uv, 0.004);
        if (u32(f_param(12u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
