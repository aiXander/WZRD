// waveLines — a generator: a sheaf of thin glowing wave lines snaking over black,
// fanning out and crossing at nodes, a brightness pulse running along each, every line
// shivering with its own audio band (first line low … last line high).
// Adapted from "xLightsAudio - waves remix" (ISF, xLights AudioFFT; from Shadertoy 4ljGD1),
// no licence stated. Ported and reworked for WZRD.
//
// The original reads a 512×2 FFT/waveform texture; here each line synthesises its
// "waveform" from three travelling harmonics whose amplitude is its band level (+ onset),
// with an idle ripple so it lives in silence. The 1/|y| glow is floored to true black and
// measured in screen pixels (|y| / |∇y|), so every line keeps one crisp width on any
// slope and in every layout: Horizontal, Vertical, Rings (round the region's centroid),
// Contours (level sets of the wall's depth: a living topographic map; Horizontal without
// a depth map) and Field contours (level sets of the picked map, e.g. regions_distance:
// lines that follow each region's outline inward; Horizontal without the map).
// Audio: `react`. A low-band kick sends a pulse out from the centre along every line.
// Surface (f_param 17–19, the map trio): Mask / Reveal by the map; Warp lifts the lines
// over the map's white (a ridge plot of the wall); Delay holds the waves back across it.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;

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
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// Triangle wave of period 2, 0..1 (the original's |mod(x, 2) − 1|).
fn tri2(x: f32) -> f32 {
    let f = x * 0.5 - floor(x * 0.5);
    return abs(f * 2.0 - 1.0);
}

// Complex multiply: turns phasor `a` by phasor `b` (both (cos, sin)).
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Per-line phasor tables (generated): the snake's step of 1/7 rad per line and its running
// sum, and the three harmonics' steps of 1.7, 2.21 and 3.57 rad per line.
const SNAKE_STEP = array<vec2<f32>, 12>(vec2<f32>(1.0000000, 0.0000000), vec2<f32>(0.9898133, 0.1423717), vec2<f32>(0.9594606, 0.2818429), vec2<f32>(0.9095604, 0.4155719), vec2<f32>(0.8411292, 0.5408342), vec2<f32>(0.7555613, 0.6550779), vec2<f32>(0.6546001, 0.7559754), vec2<f32>(0.5403023, 0.8414710), vec2<f32>(0.4149967, 0.9098229), vec2<f32>(0.2812362, 0.9596386), vec2<f32>(0.1417459, 0.9899031), vec2<f32>(-0.0006322, 0.9999998));
const SNAKE_SUM = array<vec2<f32>, 12>(vec2<f32>(1.0000000, 0.0000000), vec2<f32>(1.9898133, 0.1423717), vec2<f32>(2.9492738, 0.4242146), vec2<f32>(3.8588342, 0.8397864), vec2<f32>(4.6999634, 1.3806207), vec2<f32>(5.4555248, 2.0356985), vec2<f32>(6.1101248, 2.7916739), vec2<f32>(6.6504271, 3.6331449), vec2<f32>(7.0654238, 4.5429678), vec2<f32>(7.3466600, 5.5026064), vec2<f32>(7.4884059, 6.4925095), vec2<f32>(7.4877737, 7.4925093));
const HARM1 = array<vec2<f32>, 12>(vec2<f32>(1.0000000, 0.0000000), vec2<f32>(-0.1288445, 0.9916648), vec2<f32>(-0.9667982, -0.2555411), vec2<f32>(0.3779777, -0.9258147), vec2<f32>(0.8693975, 0.4941134), vec2<f32>(-0.6020119, 0.7984871), vec2<f32>(-0.7142657, -0.6998747), vec2<f32>(0.7860703, -0.6181371), vec2<f32>(0.5117040, 0.8591618), vec2<f32>(-0.9179308, 0.3967406), vec2<f32>(-0.2751633, -0.9613975), vec2<f32>(0.9888373, -0.1489990));
const HARM2 = array<vec2<f32>, 12>(vec2<f32>(1.0000000, 0.0000000), vec2<f32>(-0.5965565, 0.8025711), vec2<f32>(-0.2882406, -0.9575580), vec2<f32>(0.9404602, 0.3399039), vec2<f32>(-0.8338347, 0.5520143), vec2<f32>(0.0543988, -0.9985193), vec2<f32>(0.7689307, 0.6393321), vec2<f32>(-0.9718201, 0.2357238), vec2<f32>(0.3905605, -0.9205772), vec2<f32>(0.5058372, 0.8626289), vec2<f32>(-0.9940815, -0.1086366), vec2<f32>(0.6802144, -0.7330132));
const HARM3 = array<vec2<f32>, 12>(vec2<f32>(1.0000000, 0.0000000), vec2<f32>(-0.9096285, -0.4154226), vec2<f32>(0.6548481, 0.7557605), vec2<f32>(-0.2817085, -0.9595000), vec2<f32>(-0.1423479, 0.9898167), vec2<f32>(0.5406759, -0.8412310), vec2<f32>(-0.8412806, 0.5405987), vec2<f32>(0.9898298, -0.1422570), vec2<f32>(-0.9594742, -0.2817966), vec2<f32>(0.7557004, 0.6549175), vec2<f32>(-0.4153391, -0.9096667), vec2<f32>(-0.0000918, 1.0000000));

// A value across the bands: b 0 = low, 0.5 = mid, 1 = high.
fn band_mix(b: f32, lo: f32, mid: f32, hi: f32) -> f32 {
    return select(mix(mid, hi, b * 2.0 - 1.0), mix(lo, mid, b * 2.0), b < 0.5);
}

const L_HORIZONTAL: u32 = 0u;
const L_VERTICAL: u32 = 1u;
const L_RINGS: u32 = 2u;
const L_CONTOURS: u32 = 3u;
const L_FIELD: u32 = 4u;

const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    var lay = u32(f_param(0u) + 0.5);
    let n = u32(clamp(f_param(1u) + 0.5, 1.0, 12.0));
    let spread = f_param(2u);
    let level = f_param(3u);
    let lw = f_param(4u);
    let amp = f_param(5u);
    let freq = f_param(6u);
    var T = i_param(7u);                 // ∫ speed dt
    let bend = f_param(8u);
    let pulse = f_param(9u);
    var P = i_param(10u);                // ∫ pulse_speed dt
    let jitter = f_param(11u);
    let react = f_param(12u);
    let palette = u32(f_param(13u) + 0.5);
    let hue = f_param(14u);
    let gain = f_param(15u);
    let canvas_frame = f_param(16u) > 0.5;
    let sm_map = u32(f_param(17u) + 0.5);
    let sm_mode = u32(f_param(18u) + 0.5);
    let sm_amt = clamp(f_param(19u), 0.0, 1.0);

    // Contours need their field: without it they fall back to Horizontal.
    if (lay == L_CONTOURS && !depth_bound()) { lay = L_HORIZONTAL; }
    if (lay == L_FIELD && !conditioning_bound(sm_map)) { lay = L_HORIZONTAL; }
    let contour = lay == L_CONTOURS || lay == L_FIELD;

    // Surface reads: one map read (shared by Field contours and the trio), one depth read
    // for Contours, none at all at map_amount 0 in the other layouts. Blurred, so the
    // derivatives below are smooth.
    var fld = 0.0;
    if (sm_amt > 0.0 || lay == L_FIELD) {
        // Contours want a crisp field; Warp / Mask / Reveal / Delay a broader one.
        fld = conditioning_field(sm_map, uv, select(0.01, 0.004, lay == L_FIELD));
    }
    var dep = 0.0;
    if (lay == L_CONTOURS) {
        dep = surface_depth(uv, 0.003);
    }

    // Frame: the region's box (lines span it, rings round its centroid, desynced by its
    // seed) or the whole canvas.
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var box = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    var cen = vec2<f32>(0.5);
    var seed = 0.0;
    if (!canvas_frame) {
        box = region_bbox();
        cen = region_centroid();
        seed = region_seed() * TAU;
    }
    let bc = (box.xy + box.zw) * 0.5;
    let hw = max((box.zw - box.xy) * 0.5, vec2<f32>(1e-4));
    let xn = (uv.x - bc.x) / hw.x;
    let yn = (uv.y - bc.y) / hw.y;
    let R = max(min(hw.x * aspect, hw.y), 1e-4);          // frame radius, canvas heights
    let pr = (uv - cen) * vec2<f32>(aspect, 1.0) / R;
    let r = length(pr);

    if (sm_amt > 0.0 && sm_mode == M_DELAY) {
        T -= fld * sm_amt * 1.2;
        P -= fld * sm_amt * 0.8;
    }

    // A = the across coordinate the lines are level sets of; s = along (pulse);
    // q = the point the waves are functions of (on a circle for Rings, so they close).
    var A = -yn;
    var s = xn;
    var q = vec2<f32>(xn, 0.0);
    var ascale = 1.0;
    var cstep = 1.0;
    if (lay == L_VERTICAL) {
        A = xn; s = yn; q = vec2<f32>(yn, 0.0);
    } else if (lay == L_RINGS) {
        A = r;
        s = atan2(pr.y, pr.x + 1e-7) / PI;
        q = pr / max(r, 0.2) * 2.2;           // on a circle; shrinks to 0 in the middle (no singular slope)
        ascale = 0.5;
    } else if (contour) {
        // Level sets of the field, `n` of them round `level`, `spread` apart (depth's
        // relief is shallow, so its contours sit closer).
        A = select(fld, dep, lay == L_CONTOURS);
        cstep = spread * select(0.6, 0.35, lay == L_CONTOURS);
        ascale = cstep * 1.5;
    }
    if (sm_amt > 0.0 && sm_mode == M_WARP) {
        A -= fld * sm_amt * select(0.35, 0.15, contour);    // lines lift over the map's white
    }

    // Screen-space derivatives of everything that varies per pixel (the across coordinate,
    // the wave point, the time a Delay holds back), taken here in uniform control flow;
    // each line's own slope is then exact (analytic) and the mask may early-out.
    let gA = vec2<f32>(dpdx(A), dpdy(A));
    let qx = dpdx(q);
    let qy = dpdy(q);
    let gT = vec2<f32>(dpdx(T), dpdy(T));
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    // A kick: a pulse leaves the centre and runs out along every line.
    let kd = length((uv - cen) * vec2<f32>(aspect, 1.0)) / R;
    let front = kd - state.beat_phase * 1.6;
    let kick = state.onset_low * react * 2.2 * exp(-front * front * 30.0);

    // Pastel drift (the original's tint), periodic in a wrapped clock.
    let tc = state.time % 62831.853;
    let tp = vec3<f32>(2.0 + sin(tc * 0.13), 2.0 - sin(tc * 0.23), 2.0 - cos(tc * 0.19)) / 3.0;
    let pastel = tp * tp;
    let custom = c_param(0u).rgb * c_param(0u).rgb;

    // The wave directions and their screen-space rates (d/dx, d/dy of dot(q, K)).
    let K0 = vec2<f32>(1.0, 0.63);
    let K1 = vec2<f32>(1.0, 0.37);
    let K2 = vec2<f32>(-0.6, 1.0);
    let K3 = vec2<f32>(0.8, -0.9);

    let is_rings = lay == L_RINGS;
    let px = 1.0 / max(state.resolution.y, 1.0);
    let w = 0.0022 * lw;
    let kcum = 0.2 * min(1.0, 5.0 / f32(n));
    let half = 0.5 * f32(n - 1u);
    let hn = 0.5 * (f32(n) + 1.0);
    // The snake: line i's phase is line 0's + i/7, so its sine and the running sum of the
    // sines before it are line 0's phasor turned by a table entry (no sin/cos per line).
    // (Rings take it at a higher frequency: a one-lobe wobble would only shift each ring.)
    let fsn = freq * select(1.0, 2.4, is_rings);
    let a00 = dot(q, K0) * fsn - 0.6 * T + seed;
    let z0 = vec2<f32>(cos(a00), sin(a00));
    let g0 = vec2<f32>(dot(qx, K0), dot(qy, K0)) * fsn - 0.6 * gT;    // its phase gradient
    // The "waveform": three travelling harmonics shared by every line, each line further
    // along in phase by a fixed step (tables again); the band picks the mix: low lines
    // ride the broad slow one, high lines the fine fast one.
    let fs = freq * 3.0;
    let a1 = dot(q, K1) * fs + 2.6 * T + seed;
    let a2 = dot(q, K2) * fs * 2.3 - 3.7 * T + seed * 1.3;
    let a3 = dot(q, K3) * fs * 5.1 + 7.1 * T + seed * 2.1;
    let z1 = vec2<f32>(cos(a1), sin(a1));
    let z2 = vec2<f32>(cos(a2), sin(a2));
    let z3 = vec2<f32>(cos(a3), sin(a3));
    let gh1 = vec2<f32>(dot(qx, K1), dot(qy, K1)) * fs + 2.6 * gT;    // their phase gradients
    let gh2 = vec2<f32>(dot(qx, K2), dot(qy, K2)) * (fs * 2.3) - 3.7 * gT;
    let gh3 = vec2<f32>(dot(qx, K3), dot(qy, K3)) * (fs * 5.1) + 7.1 * gT;
    // Bounds for the cull: the loudest band's waveform height and its steepest slope.
    let lvl_max = max(state.audio_low, max(state.audio_mid, state.audio_high));
    let ons_max = max(state.onset_low, max(state.onset_mid, state.onset_high));
    let wamp_max = jitter * 0.07 * (0.3 + react * (1.0 * lvl_max + 0.7 * ons_max)) * 1.05;
    let gwave_max = 0.7 * length(gh1) + 0.3 * length(gh2) + 0.55 * length(gh3);
    let wl_max = w * 1.5;

    var col = vec3<f32>(0.0);
    for (var i = 0u; i < 12u; i = i + 1u) {
        if (i >= n) { break; }
        let fi = f32(i);

        // Each line adds its sine to the ones before (bend 1, the original's fanning
        // sheaf, centred) or carries its own (bend 0, a parallel ribbon).
        let zs = cmul(z0, SNAKE_STEP[i]);           // (cos, sin) of this line's phase
        let zc = cmul(z0, SNAKE_SUM[i]);            // Σ over lines 0..i
        let snake = amp * mix(0.35 * zs.y, kcum * (zc.y - hn * zs.y), bend);
        let gsnake = g0 * (amp * mix(0.35 * zs.x, kcum * (zc.x - hn * zs.x), bend));

        var base = (fi - half) * spread;
        if (is_rings) { base = (fi + 1.0) * spread * 1.8; }
        if (contour) { base = level + (fi - half) * cstep; }

        // Cull: from the snake alone and bounds on the waveform, skip the line when this
        // pixel can't reach its glow (most pixels, for most lines).
        var y0 = A - base - snake * ascale;
        var gy0 = gA - gsnake * ascale;
        var ws = ascale;
        var gextra = 0.0;
        if (is_rings) {
            ws = base * ascale;
            y0 = A - base * max(1.0 + snake * ascale, 0.35);
            gy0 = gA - gsnake * ws;
            gextra = ws * length(gsnake);
        }
        let g_ub = length(gy0) + gextra + ws * wamp_max * gwave_max;
        let d_lb = max(abs(y0) - ws * wamp_max, 0.0) / max(g_ub, 1e-6) * px;
        if (d_lb * 0.12 >= wl_max) { continue; }

        let b = select(fi / max(f32(n - 1u), 1.0), 0.5, n == 1u);
        let lvl = band_mix(b, state.audio_low, state.audio_mid, state.audio_high);
        let ons = band_mix(b, state.onset_low, state.onset_mid, state.onset_high);
        let wamp = jitter * 0.07 * (0.3 + react * (1.0 * lvl + 0.7 * ons));
        let m1 = mix(0.7, 0.2, b);
        let m3 = mix(0.05, 0.55, b);
        let h1 = cmul(z1, HARM1[i]);
        let h2 = cmul(z2, HARM2[i]);
        let h3 = cmul(z3, HARM3[i]);
        let wv = m1 * h1.y + 0.3 * h2.y + m3 * h3.y;
        let gwv = (m1 * h1.x) * gh1 + (0.3 * h2.x) * gh2 + (m3 * h3.x) * gh3;
        let X = snake + wamp * wv;
        let gX = gsnake + wamp * gwv;

        var y = A - base - X * ascale;
        var gy = gA - gX * ascale;
        if (is_rings) {
            // The wobble scales with the ring, so an inner ring never folds through the centre.
            let k = 1.0 + X * ascale;
            y = A - base * max(k, 0.35);
            gy = gA - gX * (ws * select(1.0, 0.0, k < 0.35));
        }
        let glen = max(length(gy), 1e-6);
        var fade = 1.0;
        if (contour) {
            // Where the field is steep (a depth jump) its contours bunch into a fill: fade.
            fade = smoothstep(2.0, 6.0, cstep / glen);
        }
        let d = abs(y) / glen * px;                     // canvas heights to the line

        // The pulse running along the line, plus the kick, plus the band's own level.
        let t3 = tri2(s + fi / 1.3 + P + seed * 0.3);
        let I = (mix(1.0, 0.25 + 2.6 * t3 * t3 * t3, pulse) + kick) * (1.0 + 0.35 * react * lvl);
        // The original's 1/|y| glow, floored to true black; a pulse brightens the line and
        // swells it a little (its reach stays bounded, which is what makes the cull work).
        let wl = w * (0.75 + 0.25 * min(I, 3.0));
        let g = I * max(wl / (d + 0.6 * px) - 0.12, 0.0) * fade;
        if (g > 0.0) {
            var tint = pastel;
            if (palette == 1u) {
                tint = oklch(0.8, 0.12, hue + tc * 0.05 + fi / f32(n) * 2.4);
            } else if (palette == 2u) {
                tint = oklch(0.78, 0.15, mix(0.6, 4.3, b));
            } else if (palette == 3u) {
                tint = custom;
            }
            col += tint * g;
        }
    }

    col = vec3<f32>(1.0) - exp(-col * gain);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, fld, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, fld);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
