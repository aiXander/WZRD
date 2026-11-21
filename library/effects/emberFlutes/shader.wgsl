// emberFlutes — a generator: three hourglasses of ember light on black, seen through a
// row of vertical columns. Each hourglass is a saddle a = x² − y² + c: a is 0 on a dark
// X when c = 0, and as c breathes the X opens into hyperbolas (two lobes apart round a
// dark core) or closes into one merged column. `refract` decides what the columns are:
// flat bars that each show one strip of the glow, or ribs of fluted glass that flip
// and smear it. One continuous picture across every region (canvas space).
// Audio (`react`): bass swells and pinches the saddles, mids lift the lit bars, highs
// glint the ribs. Surface (f_param 8–10, the map trio): Mask / Reveal by the picked map.

fn pcg(v0: u32) -> u32 {
    let v = v0 * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
fn h1(x: f32) -> f32 { return f32(pcg(u32(i32(x) + 32768))) * 2.3283064e-10; }
fn h2(p: vec2<f32>) -> f32 { return f32(pcg(u32(i32(p.x) + 32768) + pcg(u32(i32(p.y) + 32768)))) * 2.3283064e-10; }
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
// Light energy -> colour: deep and redder in the lows, rolling to a pale core of the
// same hue (the energy is capped, so the hottest light is pale peach and never white).
fn ember(e: f32, hue: f32) -> vec3<f32> {
    let t0 = oklch(0.68, 0.23, hue - 0.45 * exp(-e * 1.0));
    let tint = t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
    let x = 3.6 * (1.0 - exp(-e * e / (e + 0.25) / 3.6));
    return vec3<f32>(1.0) - exp(-(tint + vec3<f32>(0.012)) * x);
}
// Film grain, 2 px, 24 fps, scaled by the light it sits on: black stays exactly 0.
fn film(col: vec3<f32>, uv: vec2<f32>, amt: f32) -> vec3<f32> {
    let fr = floor(state.time * 24.0) % 512.0;
    let n = h2(floor(uv * state.resolution.xy * 0.5) + vec2<f32>(fr * 37.0, fr * 91.0));
    return col * (1.0 + (0.04 + amt * 1.1) * (n - 0.5));
}

fn field(x: f32, y: f32, t: f32, merge: f32, swell: f32) -> f32 {
    var s = 0.0;
    for (var k = 0; k < 3; k = k + 1) {
        let fk = f32(k);
        let x0 = (fk - 1.0) * 0.6 + 0.1 * sin(t * 0.11 + fk * 2.1);
        let dx = x - x0;
        let dy = y - 0.06 * sin(t * 0.07 + fk * 4.0);
        let c = (merge - 0.5) * 1.6 + 0.45 * sin(t * 0.29 + fk * 2.4) + 0.3 * swell;
        let wy = 0.3 + 0.08 * sin(t * 0.17 + fk * 1.3);
        let a = dx * dx / 0.0256 - dy * dy / (wy * wy) + c;
        let band = a * a / (a * a + 0.04);
        let side = smoothstep(-0.1, 0.7, a);
        let g = band * mix(0.6, 1.0, side) * exp(-dx * dx * 14.0 - dy * dy * 5.0) * (1.0 + 0.1 * swell);
        let hot = side * exp(-dx * dx * 45.0 - dy * dy * 28.0);
        s += g * g * g * (1.0 + 1.5 * hot);
    }
    return s;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let flutes = f_param(0u);
    let refract = f_param(1u);
    let merge = f_param(3u);
    let hue = f_param(4u);
    let react = f_param(5u);
    let grain = f_param(6u);
    let gain = f_param(7u);
    let amount = f_param(10u);
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let t = i_param(2u);
    let y = uv.y - 0.5;

    // Columns: `flutes` across the canvas; as flat bars, neighbours merge into wider ones.
    // Glass ribs are never quite straight: a slow waver along their length.
    let cx = uv.x * flutes + refract * 0.16 * sin(uv.y * 23.0 + 5.0 * sin(uv.y * 7.0 + uv.x * 3.0));
    let i0 = floor(cx);
    let pair = floor(i0 * 0.5);
    let merged = h1(pair + 7.0) < 0.45 * (1.0 - refract);
    let lo = select(i0, pair * 2.0, merged);
    let wd = select(1.0, 2.0, merged);
    let s = (cx - lo) / wd - 0.5;
    let xc = ((lo + 0.5 * wd) / flutes - 0.5) * aspect;
    let wcell = wd / flutes * aspect;
    // A rib is a lens: it shows the glow behind it flipped and stretched three ribs wide.
    let xs = xc - refract * s * wcell * 3.0;
    let hg = h1(lo + 13.0);
    let rib = 1.0 - refract * 0.7 * (4.0 * s * s);

    let swell = react * (0.5 * state.audio_low + 0.12 * state.onset_low);
    var e = field(xs, y, t, merge, swell) * 3.2 * mix(0.8 + 0.4 * hg, 1.0, refract) * rib;
    if (refract > 0.0) {
        // The glint each rib throws where it focuses the light.
        let sg = (s - 0.28) * 9.0;
        e += field(xc, y, t, merge, swell) * exp(-sg * sg) * refract * (1.6 + 0.8 * react * state.audio_high);
    }
    // Lit bars: a few columns glow over their whole height, each breathing on its own.
    let lit = smoothstep(0.82, 0.97, h1(lo + 29.0));
    let breath = 0.5 + 0.5 * sin(t * (0.13 + 0.2 * hg) + hg * 40.0);
    let vy = max(1.0 - 2.6 * y * y, 0.0);
    e += lit * (1.0 - refract) * breath * breath * 0.55 * vy * vy * (1.0 + react * 0.6 * state.audio_mid);
    var col = ember(e, hue);
    col = film(col, uv, grain);
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(8u) + 0.5), uv, 0.004);
        if (u32(f_param(9u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}