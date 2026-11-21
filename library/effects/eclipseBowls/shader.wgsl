// eclipseBowls — a generator: two shallow bowls of light meeting at a soft dark
// horizon, one hanging above it and its mirror rising below. A bowl is a lit volume,
// not a disc: a huge soft glow blooms out of its opening, wider than the bowl and
// fading over half the frame; only the bowl's lower arc is crisp; two crescents hug
// the rim near its tips and burn brightest; outside the rim, below the tips, a soft
// shadow wedge thins the light down to the horizon. `pillars` adds thin hot vertical
// lines with wide halos, and steps the arc between the panels they divide. Everything
// breathes on slow clocks that never line up: the gap, the radius, where the
// crescents sit, which side and which bowl carries the light. Framed once on the
// canvas (`frame` 1) or on each region's own box (0).
// Audio (`react`): bass opens the horizon and swells the glow, a kick flares the
// crescents, highs lift the pillars. Surface (f_param 9–11, the map trio): Mask / Reveal.

const DEPTH: f32 = 0.55;    // bowl depth, in bowl half-widths
const RC: f32 = 1.1841;     // radius of the circle that arc is cut from: (1 + DEPTH²) / (2 DEPTH)

fn pcg(v0: u32) -> u32 {
    let v = v0 * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
fn h2(p: vec2<f32>) -> f32 { return f32(pcg(u32(i32(p.x) + 32768) + pcg(u32(i32(p.y) + 32768)))) * 2.3283064e-10; }
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(h2(i), h2(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(h2(i + vec2<f32>(0.0, 1.0)), h2(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
// Light energy -> colour. iris 0: one warm hue, redder in the lows. iris 1: the hue
// runs with the energy like a thin film: blue skirt, pink body, amber heart. The
// energy is capped, so the hottest light is a pale tint of the hue and never white.
fn ember(e: f32, hue: f32, iris: f32) -> vec3<f32> {
    let h = hue - 0.45 * exp(-e * 1.0) * (1.0 - iris) - iris * 4.4 * exp(-e * 1.5);
    let t0 = oklch(0.68, 0.23, h);
    let tint = t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
    let x = 3.6 * (1.0 - exp(-e * e / (e + 0.25) / 3.6));
    return vec3<f32>(1.0) - exp(-(tint + vec3<f32>(0.012)) * x);
}
// Film grain: one projector pixel fine, 24 fps, strongest in the mid light and
// fading in the hot cores; scaled by the light it sits on, so black stays exactly 0.
fn film(col: vec3<f32>, uv: vec2<f32>, amt: f32) -> vec3<f32> {
    let fr = floor(state.time * 24.0) % 512.0;
    let n = h2(floor(uv * state.resolution.xy) + vec2<f32>(fr * 37.0, fr * 91.0));
    let lum = max(col.r, max(col.g, col.b));
    return col * (1.0 + (0.03 + amt * 0.8 * (1.0 - 0.7 * lum)) * (n - 0.5));
}

// One bowl, in bowl half-widths: q.y is the height above its lowest point, the rim
// tips sit at (±1, DEPTH). `tc` is where along the arc the crescents sit (0 centre,
// 1 tips), `bal` leans the light left or right, `px` is one projector pixel, `lift`
// raises the arc alone (the pillars' stepped panels) and `reach` stretches the bloom
// upward on a tall frame.
fn bowl(q: vec2<f32>, tc: f32, bal: f32, fill: f32, flare: f32, t: f32, px: f32, lift: f32, reach: f32, hz: f32) -> f32 {
    let dc = length(vec2<f32>(q.x, q.y - lift) - vec2<f32>(0.0, RC)) - RC;   // < 0 inside the circle the arc is cut from
    let ax = abs(q.x);
    let yt = q.y - lift - DEPTH;                        // height above the opening
    // What the bowl hides. Its arc is the one crisp edge; above the opening everything
    // is open; beyond the tips the shadow falls away along a slanted wedge towards the
    // horizon, softer the further out, so no straight edge is left anywhere.
    let crisp = (1.0 - smoothstep(-px, px, dc)) * (1.0 - smoothstep(0.0, 0.12, yt));
    let interior = (1.0 - smoothstep(0.93, 1.0, ax)) * smoothstep(-0.1, 0.0, yt);
    let out = max(ax - 1.0, 0.0);
    let w = 0.07 + 1.5 * out;
    // (`hz` is the height above the horizon: out there the light thins to nothing on it.)
    let thin = smoothstep(0.0, 1.0, hz);
    let open = smoothstep(-w, 1.6 * w, yt + min(0.75 * out, 0.45)) * thin * thin;
    let occ = max(max(crisp, interior), open);

    // The glow: a cloud blooming out of the opening, wider than the bowl, long upward.
    let cy = q.y - (DEPTH + 0.3);
    let gy = cy / select(0.9, 3.4 * reach, cy > 0.0);
    let gx = q.x / (1.15 + 0.3 * max(cy, 0.0));
    let cloud = exp(-(gx * gx + gy * gy) * 1.0);
    let hx = q.x / 0.85; let hy = (cy + 0.05) / 0.5;
    let heart = exp(-(hx * hx + hy * hy));     // the brightest air, just above the opening
    let halo = exp(-q.x * q.x / 6.0 - max(q.y - DEPTH, 0.0) / (3.2 * reach)) * 0.3;
    // A slow mist rising through it: the light is never quite even.
    let mist = 0.6 * vnoise(q * 0.9 + vec2<f32>(t * 0.021, -t * 0.045))
             + 0.4 * vnoise(q * 2.1 + vec2<f32>(-t * 0.034, -t * 0.06) + vec2<f32>(17.0, 5.0));
    let body = (cloud * cloud * 0.45 + cloud * 0.15 + heart * 0.45 + halo) * (0.78 + 0.44 * mist);

    // The crescents: light caught on the inside of the rim, hottest near the tips.
    let din = min(dc, 0.0);
    let dout = max(dc, 0.0);
    let da = (ax - tc) / 0.36;
    let tip = exp(-da * da) * (1.0 - smoothstep(-0.02, 0.3, yt));
    let side = 1.0 + bal * clamp(q.x, -1.0, 1.0);
    let soft = exp(din * 4.0 - dout * 9.0);
    let hot = exp(din * 30.0 - dout * 40.0);
    // A faint line of light along the whole arc, so the bowl's floor reads as glass.
    let lip = exp(din * 60.0 - dout * 80.0) * (1.0 - smoothstep(-0.05, 0.1, yt)) * 0.25;
    return occ * (fill * body + side * tip * (soft * soft * 1.5 + hot * (2.2 + flare))) + lip * fill;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let size = f_param(0u);
    let pillars = f_param(2u);
    let hue = f_param(3u);
    let iris = f_param(4u);
    let react = f_param(5u);
    let grain = f_param(6u);
    let gain = f_param(8u);
    let amount = f_param(11u);
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let t = i_param(1u);
    var bb = region_bbox();
    if (f_param(7u) > 0.5) { bb = vec4<f32>(0.0, 0.0, 1.0, 1.0); }
    let c = 0.5 * (bb.xy + bb.zw);
    let hh = max(0.5 * (bb.w - bb.y), 1e-3);
    var p = (uv - c) * vec2<f32>(aspect, 1.0) / hh;     // frame half-heights, y up
    p.y = -p.y;

    let R = size * 0.3 * (1.0 + 0.06 * sin(t * 0.13));  // bowl half-width
    let g = 0.03 + 0.14 * (0.5 + 0.5 * sin(t * 0.21 + 1.0)) + react * 0.1 * state.audio_low;
    let tc = 0.86 + 0.12 * sin(t * 0.17);
    let bal = 0.55 * sin(t * 0.09 + 2.0);
    let fill = 0.8 + 0.2 * sin(t * 0.23) + react * 0.2 * state.audio_low;
    let flare = react * 1.2 * state.onset_low;
    let tide = 0.2 * sin(t * 0.05);
    let top = p.y > 0.0;
    let ay = abs(p.y);
    let px = 1.3 / (R * hh * state.resolution.y);
    var q = vec2<f32>(p.x, ay) / R;
    q.y -= g;
    // Only near pillars = 1 the arc steps up in the outer panels, as cut glass would:
    // the arc alone moves (a crisp curved lip per panel), the glow stays where it is.
    let lift = smoothstep(0.75, 1.0, pillars) * 0.16 * smoothstep(0.5 - px, 0.5 + px, abs(q.x));
    // A tall frame (a curtain, a tower) lets the bloom run further up.
    let tall = smoothstep(0.8, 1.4, (bb.w - bb.y) / max((bb.z - bb.x) * aspect, 1e-3));
    var e = bowl(q, select(tc - 0.06, tc, top), select(-bal, bal, top), fill, flare,
                 select(t + 40.0, t, top), px, lift, 1.0 + 0.6 * tall, q.y + g) * select(0.82 - tide, 0.92 + tide, top);

    // Pillars: thin hot lines half a bowl-width apart with wide halos, brightest where
    // they leave the arc and fading upward; a dimmer run continues below it.
    var core = 0.0;
    if (pillars > 0.0) {
        let k = clamp(floor(q.x * 2.0 + 0.5), -2.0, 2.0);
        let xk = 0.5 * k;
        let dx = abs(q.x - xk);
        let base = RC - sqrt(max(RC * RC - xk * xk, 0.0)) + smoothstep(0.75, 1.0, pillars) * 0.16 * select(0.0, 1.0, abs(k) > 1.5);
        let hgt = q.y - base;
        let up = max(hgt, 0.0);
        let rise = select(0.1 + 0.9 * exp(hgt * 7.0), exp(-up * (1.5 - 0.7 * pillars)), hgt > 0.0) * select(1.0, exp(hgt * 2.0), hgt < 0.0);
        let live = (0.75 + 0.25 * sin(t * 0.37 + k * 1.7)) * (1.0 + 0.5 * react * state.audio_high)
                 * (1.0 - 0.22 * abs(k));
        let halo = exp(-dx * 4.2 / (1.0 + 1.4 * up));
        core = exp(-dx / (0.9 * px)) * rise * rise * live * pillars * pillars;
        // The halo belongs to the lit side of the arc; only the thin line runs on below it.
        let lit_side = select(exp(hgt * 9.0), 1.0, hgt > 0.0);
        e += pillars * live * rise * (halo * halo * 0.8 * lit_side + exp(-dx / (0.9 * px)) * 1.2);
    }
    // The light dies away before the frame's top and bottom: no cut edge.
    let frame_fade = 1.0 - smoothstep(0.6 + 0.2 * tall, 1.0, ay);
    e *= frame_fade * frame_fade;

    var col = ember(e * 1.5, hue, iris);
    col += (vec3<f32>(1.0) - col) * clamp(core * frame_fade, 0.0, 1.0) * 0.8;   // white-hot line cores
    col = film(col, uv, grain);
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        if (u32(f_param(10u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
