// paintOver — a painting that is never repainted, only painted over.
// Library footage effect, a fork of `impastoDabs`. Audio: drive `sheen`.
//
// The memory IS the canvas (full resolution, one update a frame): rgb = the paint's colour
// (square root, on the floss palette; the dab's own stray rides in the three signs),
// a = how thick the paint lies. A dab, once laid, never moves or changes colour.
// `update()` lays new dabs on top. Every cell of a grid gets a turn once in 25 frames, in a
// pattern that leaves exactly one candidate dab within reach of a pixel per frame. On its
// turn a cell lays a dab only if the canvas at the dab's middle is out of date: the clip
// there would now give another paint, and has moved further from the old one than `steady`
// allows (`pace` = how many of those turns are taken). `restless` lays dabs though nothing
// changed. The dab takes the clip's colour at its middle (`floss`, `saturation`), the
// direction of the form there (`angle`, `scatter`; calm areas swirl), and paints only the
// pixels whose clip colour is near its own (`keep`). Dark is scraped back to the bare wall
// (`blacks`). `decay` is how well paint lasts (1 = for ever): it thins, each dab at its own
// speed, from its rim and its furrows, and what has dissolved stays dark until the clip
// changes there.
// `effect()` lights the canvas: the thickness is a height field under a light that turns
// (`relief`, `sheen`, `turn`), and `variegate` shades each dab by its stray.
// Cut dials: `bristle`, `follow`, `patches`, `outline` and `outline_paint` stay declared in the
// descriptor, hidden, so a show that saved them still loads. They are not read: `bristle`
// and `patches` are the constants below, dabs always follow the form, there is no outline.
fn fx_in(uv: vec2<f32>) -> vec4<f32> { return sample_image(uv); }
fn box_lo() -> vec2<f32> { return image_extent().xy; }
fn box_hi() -> vec2<f32> { return image_extent().zw; }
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


const PI: f32 = 3.14159265;
const BRISTLE: f32 = 0.736;   // how torn a dab's ends are and how deep its furrows
const PATCH: f32 = 151.0;     // px: the size of the swirls in calm areas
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



// A dab's stray rides in the signs of its colour (three bits): the colour itself stays exact,
// so the canvas can be compared with the clip.
fn stray_of(c: vec3<f32>) -> f32 { return dot(step(c, vec3<f32>(0.0)), vec3<f32>(1.0, 2.0, 4.0)) / 7.0; }
fn paint_of(c: vec3<f32>) -> vec3<f32> { return max(abs(c) - vec3<f32>(0.002), vec3<f32>(0.0)); }
fn update(uv: vec2<f32>) -> vec4<f32> {
    let res = state.resolution.xy;
    let ft = feedback_texel();
    let lb = layer.layer_box;
    let me = vec2<i32>(floor((uv - lb.xy) / ft));
    let age = feedback_age();
    if (age == 0u) { return vec4<f32>(0.0); }
    var prev = load_feedback(me);
    // paint thins with age, each dab at its own speed, until the wall is bare. Its colour
    // stays as the record of what was painted, so a dissolved spot is not laid again until
    // the clip changes there.
    let dec = clamp(f_param(16u), 0.0, 1.0);
    if (dec < 1.0 && prev.a > 0.0) {
        let rate = select(-1.33 * log(dec), 1e4, dec <= 0.0);
        let less = rate * state.dt * (0.5 + stray_of(prev.rgb));
        prev.a = max(prev.a - less, 0.0);
    }
    if (!in_box(uv)) { return prev; }
    let size = clamp(f_param(0u), 3.0, 40.0);
    let aspect = clamp(f_param(1u), 1.0, 6.0);
    let p = uv * res;

    // The grid: one dab per cell and turn, its middle anywhere in the cell; the cell is half
    // the longest dab's half length, so a dab reaches at most 2 cells. A cell's turn comes
    // once in 25 frames, and the cells whose turn it is lie 5 apart: exactly one of them is
    // within reach of a pixel, and dabs laid in the same frame never overlap.
    let half_w0 = 0.5 * size;
    let longest = half_w0 * (aspect + 0.3);
    let cell = max(size * 0.7, longest * 0.5);
    let c0 = floor(p / cell);
    let k = (age % 25u) * 12u % 25u;                               // the turns, well spread
    let q = vec2<f32>(f32(k % 5u), f32(k / 5u)) - c0 + 2.0;
    let c = c0 + q - floor(q / 5.0) * 5.0 - 2.0;
    let nv = (age / 25u) % 4096u;                                  // which turn: the dab's seed
    let cs = c + vec2<f32>(f32(nv % 64u) * 37.0 + f32(nv / 64u) * 11.0, f32(nv % 64u) * 27.0);
    let h1 = blue_noise(cs);                                       // xy middle, z angle
    // chance and stray from a hash of their own: the noise tile repeats, and a dab chosen
    // by it would come back in the same rows
    let hc = hash22(c + vec2<f32>(131.0, 71.0) * f32(nv));
    let pace = clamp(f_param(14u), 0.0, 1.0);
    let restless = clamp(f_param(15u), 0.0, 1.0);
    let turn_s = 25.0 * state.dt;                                  // seconds between a cell's turns
    let p_new = clamp(pace * pace * 2.4 * turn_s, 0.0, 1.0);
    let p_idle = clamp(restless * restless * 2.0 * turn_s, 0.0, 1.0);
    if (hc.x >= max(p_new, p_idle)) { return prev; }
    let mid = (c + h1.xy) * cell;
    let d = p - mid;
    if (dot(d, d) > longest * longest) { return prev; }

    // no dab has its middle off the clip: its record on the canvas would never be laid
    let muv = mid / res;
    if (any(muv < box_lo() + 1.0 / res) || any(muv > box_hi() - 1.0 / res)) { return prev; }
    let pm = src(muv);
    let floss = clamp(f_param(7u), 0.0, 1.0);
    let blacks = clamp(f_param(10u), 0.0, 1.0);
    // the paint this dab would be: the clip's colour at its middle on the floss palette;
    // dark is no paint (scraped back to the wall)
    var paint = vec3<f32>(0.0);
    let bare = dot(pm, LUMA) < blacks * 0.5;
    if (!bare) { paint = sqrt(from_oklab(floss_of(pm, floss, max(f_param(9u), 0.0), vec2<f32>(0.0)))); }
    if (hc.x >= p_idle) {
        // laid only where the canvas is out of date: it would be another paint than the one
        // there, and the clip has moved further from that paint than `steady` allows
        let was = paint_of(load_feedback(vec2<i32>(floor((muv - lb.xy) / ft))).rgb);
        let steady = clamp(f_param(4u), 0.0, 1.0);
        let qf = 0.9 / floor(mix(4.0, 18.0, floss)) + 1.5 * mix(0.07, 0.014, floss);   // the palette's coarseness
        let tol = steady * steady * (1.6 * qf + 0.25);
        let dn = paint - was;
        let dm = pm - was;
        // (a bare spot is always out of date for a dab that has paint)
        if (dot(dn, dn) < 1e-4 || (dot(was, was) > 0.0 && dot(dm, dm) < tol * tol)) { return prev; }
    }
    // its direction: the form's at its middle; calm areas swirl slowly
    let base = f_param(5u) * PI;
    let fl = flow_at(muv, max(8.0, size * 2.0));
    var del = atan2(fl.y, fl.x) - base;
    del = del - floor(del / PI + 0.5) * PI;
    del = mix(wob(mid / PATCH, 3.0).x * PI * 0.5, del, smoothstep(0.08, 0.3, fl.z));
    let ang = base + del + (h1.z - 0.5) * clamp(f_param(3u), 0.0, 1.0) * 1.8;
    let t = vec2<f32>(cos(ang), sin(ang));
    let lu = dot(d, t);
    let lv = dot(d, vec2<f32>(-t.y, t.x));
    let vary = clamp(f_param(2u), 0.0, 1.0);
    let h2 = blue_noise(cs + vec2<f32>(23.0, 41.0));               // x length, y width
    let half_w = half_w0 * (1.0 - 0.4 * vary * h2.y);
    if (abs(lv) > half_w) { return prev; }
    let half_l = half_w0 * aspect * (1.0 - 0.6 * vary * h2.x);
    // the ends: a little rounded, and torn bristle by bristle
    let nb = max(2.0, floor(size / 1.3));                          // bristles across a dab
    let vb = lv / half_w;
    let bi = floor((vb * 0.5 + 0.5) * nb);
    let hb = blue_noise(vec2<f32>(bi + h1.x * 61.0, h1.y * 59.0 + 7.0 * sign(lu)));
    let end = half_l * (1.0 - 0.4 * BRISTLE * hb.x * hb.x) * sqrt(1.0 - 0.3 * vb * vb) + half_w * 0.3;
    if (abs(lu) > end) { return prev; }
    // a dab does not paint over a part of the clip that is another colour than its own
    let keep = clamp(f_param(6u), 0.0, 1.0);
    let tolk = 0.045 / max(keep * keep, 0.002);
    let own = src(uv);
    let dc = pm - own;
    // a spot that has never held paint and is not dark takes the first dab that comes, near
    // its colour or not (an underpainting; later dabs correct it), so big dabs leave no holes
    let first = dot(prev.rgb, prev.rgb) == 0.0 && dot(own, LUMA) >= blacks * 0.5;
    if (!first && dot(dc, dc) > tolk * tolk) { return prev; }
    let du = end - abs(lu);
    let dv = half_w - abs(lv);
    let rise = smoothstep(0.0, max(1.2, half_w * 0.45), min(du, dv));
    let lane = blue_noise(vec2<f32>(bi + h1.x * 61.0, h1.y * 59.0 + 3.0)).z;
    let hh = clamp(mix(1.0, 0.45 + 0.55 * lane, BRISTLE) * (0.35 + 0.65 * rise), 0.25, 1.0);
    let bits = floor(hc.y * 7.999);
    let sg = vec3<f32>(1.0) - 2.0 * (floor(vec3<f32>(bits, bits * 0.5, bits * 0.25)) - 2.0 * floor(vec3<f32>(bits * 0.5, bits * 0.25, bits * 0.125)));
    if (bare) { return vec4<f32>(0.0); }
    return vec4<f32>((paint + vec3<f32>(0.002)) * sg, hh);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let relief = clamp(f_param(11u), 0.0, 1.0);
    let variegate = clamp(f_param(8u), 0.0, 1.0);
    let sheen = clamp(f_param(12u), 0.0, 2.0);
    let gain = f_param(17u);
    let map_amount = clamp(f_param(24u), 0.0, 1.0);
    let lb = layer.layer_box;
    let me = vec2<i32>(floor((uv - lb.xy) / feedback_texel()));
    let c = load_feedback(me);
    let h = c.a;
    let stray = stray_of(c.rgb);
    let g = vec2<f32>(load_feedback(me + vec2<i32>(1, 0)).a - load_feedback(me - vec2<i32>(1, 0)).a,
                      load_feedback(me + vec2<i32>(0, 1)).a - load_feedback(me - vec2<i32>(0, 1)).a) * 0.5;
    let la = i_param(13u) * TAU;
    let ldir = vec2<f32>(cos(la), sin(la));

    let pc = paint_of(c.rgb);
    // thin paint lets the dark wall through: a dab dissolves from its rim and its furrows
    var col = pc * pc * smoothstep(0.0, 0.22, h);
    let tone = sqrt(dot(col, LUMA));
    // each dab's own shade and a little warm or cool
    let s2 = fract(stray * 5.37) - 0.5;
    col *= (1.0 + (stray - 0.5) * 0.8 * variegate) * (vec3<f32>(1.0) + vec3<f32>(s2, 0.0, -s2) * 0.35 * variegate);
    // thin paint in the furrows between bristles is a little darker
    col *= 0.62 + 0.5 * h;
    // the slope that faces the light is lit, the one that faces away is in shadow
    let slope = -dot(g, ldir);
    col *= clamp(1.0 + relief * 3.2 * slope, 0.45, 2.2);
    // wet paint: a slope tilted toward the light flashes
    let n = normalize(vec3<f32>(-g * 6.0, 1.0));
    let hv = normalize(vec3<f32>(ldir * 0.8, 0.6) + vec3<f32>(0.0, 0.0, 1.0));
    let spec = pow(max(dot(n, hv), 0.0), 28.0);
    col += (col * 1.6 + vec3<f32>(0.25)) * spec * sheen * (0.3 + 0.7 * tone) * step(0.001, h);

    var out = max(col, vec3<f32>(0.0)) * gain;
    if (map_amount > 0.0) {
        let field = conditioning_field(u32(f_param(22u)), uv, 0.004);
        if (u32(f_param(23u)) == 0u) { out *= mix(1.0, field, map_amount); }
        else { out *= smoothstep(map_amount - 0.1, map_amount, field); }
    }
    return vec4<f32>(out, max(out.r, max(out.g, out.b))) * mask;
}
