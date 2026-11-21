// comic — footage printed as a four-colour comic page: cyan, magenta and yellow dot
// screens on paper, under a black key plate.
// Library footage effect. Audio: drive `shade`.
//
// The memory's alpha carries flow-based DoG lines (as in `rotoCel`). `effect()` separates the
// flattened picture into the three process inks, each in a few flat tints (`tints`: the
// percentages a colourist could order), and prints every ink as its own screen of dots at its
// own angle, `misprint` pixels off register. The colours of the picture exist only as dots of
// those three inks overlapping on paper. The key plate (ink; black = no light) carries the
// shadows as solid black with a coarser dot edge (`shade`) and the key line. `detail` reads
// the tone against its surroundings so pale and dark areas still separate.
// `decay` (retention per second = decay⁴) ghosts the drawing before.
// How it sees the picture (shared by the Style worlds effects). `blur_source` hands the
// engine the clip's structure tensor, so one blurred read gives the smoothed tensor: which way
// the form runs at this spot, and how strongly. The memory (half resolution, four steps a
// frame; `feedback_age() % 4` is the step) then runs a flow-aligned bilateral filter: across
// the form from the clip, along it, across, along. What is alike merges into flat shapes and
// edges stay cut where the picture cuts them (`simplify` = the filter's reach). The drawing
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
fn drawing(t: f32) -> f32 { return floor(t * clamp(f_param(8u), 1.0, 60.0)); }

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
        let p0 = uv;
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
        let dec = clamp(f_param(9u), 0.0, 1.0);
        let keep = select(pow(dec, 4.0 / clamp(f_param(8u), 1.0, 60.0)), 0.0, dec <= 0.0 || age < 4u);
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

// one ink's screen: dots of the tint's size on a grid at `ang`; 1 = ink. Tints are flat
// (the amount is cut into `tints` steps), and the cut between two tints is crisp.
fn screen(p: vec2<f32>, pitch: f32, ang: f32, a: f32) -> f32 {
    let c = cos(ang); let s = sin(ang);
    let q = vec2<f32>(c * p.x + s * p.y, -s * p.x + c * p.y) / pitch;
    let f = fract(q) - 0.5;
    // the radius that covers `a` of the cell (0.5 touches the neighbours, 0.71 fills it)
    let aa = clamp(a, 0.0, 1.0);
    let r = mix(sqrt(aa) * 0.564, 0.72, smoothstep(0.7, 1.0, aa));
    return smoothstep(0.7, -0.7, (length(f) - r) * pitch) * step(0.02, a);
}
fn tint(a: f32, n: f32) -> f32 { return floor(clamp(a, 0.0, 1.0) * n + 0.5) / n; }
// the flattened picture as paint amounts (0..1 per ink) at a spot, with `detail`
// `wide_l` = the tone of the surroundings, `amp` = how much the difference from it counts
fn inks(uv: vec2<f32>, sat: f32, wide_l: f32, amp: f32) -> vec4<f32> {
    let m = sample_feedback(uv).rgb;
    let lift = 0.2 * tanh((dot(m, LUMA) - wide_l) * amp / 0.2);
    var c = m + vec3<f32>(lift);
    let g = dot(c, LUMA);
    c = clamp(vec3<f32>(g) + (c - vec3<f32>(g)) * sat, vec3<f32>(0.0), vec3<f32>(1.0));
    // an ink covers what the paper must not reflect of its third of the light (c is the
    // square root of light); the black plate takes only the deepest dark
    let top = max(c.r, max(c.g, c.b));
    return vec4<f32>(vec3<f32>(1.0) - pow(c, vec3<f32>(1.1)), 1.0 - smoothstep(0.06, 0.3, top));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let detail = clamp(f_param(1u), 0.0, 1.0);
    let line = clamp(f_param(2u), 0.0, 1.0);
    let pitch = clamp(f_param(3u), 3.0, 40.0);
    let tints = clamp(round(f_param(4u)), 2.0, 8.0);
    let shade = clamp(f_param(5u), 0.0, 1.0);
    let sat = max(f_param(6u), 0.0);
    let misprint = f_param(7u);
    let gain = f_param(10u);
    let map_amount = clamp(f_param(13u), 0.0, 1.0);
    let res = state.resolution.xy;
    let p = uv * res;

    // each plate sits a little off the key plate, each its own way
    let oc = vec2<f32>(0.9, 0.4) * misprint;
    let om = vec2<f32>(-0.5, 0.8) * misprint;
    let oy = vec2<f32>(-0.3, -0.9) * misprint;
    // detail: less of it beside a strong edge, where it would draw a halo
    var amp = 0.0; var wide_l = 0.0;
    if (detail > 0.0) {
        let tg = sample_image_blur(uv, 0.02);
        amp = detail * 3.0 / (1.0 + sqrt(max(tg.x + tg.y, 0.0)) * 20.0);
        wide_l = dot(sample_feedback_blur(uv, 0.02).rgb, LUMA);
    }
    let ic = inks(uv + oc / res, sat, wide_l, amp).x;
    let im = inks(uv + om / res, sat, wide_l, amp).y;
    let key = inks(uv, sat, wide_l, amp);
    let iy = inks(uv + oy / res, sat, wide_l, amp).z;
    let dc = screen(p + oc, pitch, 0.2618, tint(ic, tints));
    let dm = screen(p + om, pitch, 1.3090, tint(im, tints));
    let dy = screen(p + oy, pitch, 0.0, tint(iy, tints));
    // process inks on paper: each takes its own third of the light away
    let paper = c_param(0u).rgb * c_param(0u).rgb;
    var col = paper;
    col *= mix(vec3<f32>(1.0), vec3<f32>(0.0, 0.42, 0.87), dc);
    col *= mix(vec3<f32>(1.0), vec3<f32>(0.85, 0.0, 0.26), dm);
    col *= mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.89, 0.0), dy);

    // the key plate: shadows as solid ink that breaks into dots at its edge, and the line
    var k = screen(p, pitch * 0.75, 0.7854, key.w * mix(0.0, 1.6, shade));
    if (line > 0.0) {
        let h = sample_feedback(uv).a;
        let e = -(h + mix(0.008, -0.006, line)) * 140.0;
        k = max(k, smoothstep(0.25, 0.75, e));
    }
    let ink = c_param(1u).rgb;
    col = mix(col, ink * ink, k);

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(11u)), uv, 0.004);
        if (u32(f_param(12u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
