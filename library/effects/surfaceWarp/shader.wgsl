// surfaceWarp — the surface's own photo, warped, projected back onto the surface,
// so the wall itself seems to move. Library effect. Audio: `play` does it.
//
// The photo binds by itself (`"default": "surface"` in the descriptor: the pack's
// lit crop, whole canvas, frame for frame with the wall, and its darkened surface
// for `lit_dark` when the pack has both). An `image` param in the scene overrides it
// (a clip via an agent); on a clip set `compensate` to 0, it only means something
// against a photo of the wall.
//
// What sells it is `compensate`. A wall lit by a projector shows reflectance ×
// light, and the lit photo *is* that reflectance (the wall under white light).
// Projecting the warped photo straight shows the real wall's static detail
// multiplied with the moving copy: two walls, one of them refusing to move.
// Projecting warped ÷ rest cancels the real detail wherever the projector has the
// headroom, leaving only the moved one: at rest that ratio is a flat flood, and any
// visible detail comes from the warp alone. That only holds at pixel-perfect
// registration, so by default (`comp_blur` > 0) the divisor is the wall's broad
// reflectance, not its fine detail: see `wall_broad`.
//
// `wall_colour` decides what colour that flood is. Dividing per channel also cancels
// the wall's colour, so the light is white with complementary fringes wherever the
// photo's colour isn't the wall's. Dividing by brightness alone (the photo's largest
// channel, so the flood stays in range) cancels the same detail and leaves the light
// in the wall's own colours, which is what `saturation` and `hue` then act on.
//
// One signal (`play`) moves one displacement field (`warp`). The field is in
// aspect-correct canvas-height units, so `amount` is roughly the peak travel as a
// fraction of the canvas height. All clocks are stateless: a hit's progress comes
// from the onset envelope itself (1 − envelope), so nothing here needs last frame.

// The one place this effect reads its image.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const TAU: f32 = 6.2831853;

// The photo at `dark` between lit (0) and dark (1), or the only one there is.
// Mirror-repeats inside the image's box, so a warp never pulls in a black seam.
fn read_base(uv: vec2<f32>, dark: f32) -> vec3<f32> {
    let b = layer.image_box;
    let size = max(b.zw - b.xy, vec2<f32>(1e-6));
    let l = (uv - b.xy) / size;
    let m = 1.0 - abs(fract(l * 0.5) * 2.0 - 1.0);
    let at = b.xy + m * size;
    let lit = fx_in(at).rgb;
    if (dark <= 0.0 || !image_alt_bound()) {
        return lit;
    }
    return mix(lit, sample_image_alt(at).rgb, dark);
}

// Cubic B-spline weights for fractional position `v` (GPU Gems 2, ch. 20).
fn bspline_weights(v: f32) -> vec4<f32> {
    let n = vec4<f32>(1.0, 2.0, 3.0, 4.0) - v;
    let s = n * n * n;
    let x = s.x;
    let y = s.y - 4.0 * s.x;
    let z = s.z - 4.0 * s.y + 6.0 * s.x;
    return vec4<f32>(x, y, z, 6.0 - x - y - z) / 6.0;
}

// `read_base` through a cubic B-spline (four bilinear reads). A warp shifts the
// photo by a sub-pixel amount that drifts across the surface; bilinear is sharp at
// whole-pixel shifts and soft at half ones, so fine regular texture (roof tiles)
// turned into slowly sliding bands of sharp and soft: moiré, and `compensate`
// amplified it by dividing by the sharp photo. The B-spline is equally soft at
// every shift. Used for every read the light is made of (moved, rest, wall), so the
// ratio compares like with like (unless `comp_blur` replaces the wall read with
// `wall_broad`); the edge and depth taps stay bilinear.
fn read_base_smooth(uv: vec2<f32>, dark: f32) -> vec3<f32> {
    let b = layer.image_box;
    let size = max(b.zw - b.xy, vec2<f32>(1e-6));
    let dims = vec2<f32>(textureDimensions(image_tex, 0));
    let texel = size / dims;
    let c = (uv - b.xy) / texel - 0.5;
    let f = fract(c);
    let i = c - f;
    let wx = bspline_weights(f.x);
    let wy = bspline_weights(f.y);
    let sw = vec4<f32>(wx.x + wx.y, wx.z + wx.w, wy.x + wy.y, wy.z + wy.w);
    let o = (i.xxyy + vec4<f32>(-0.5, 1.5, -0.5, 1.5) + vec4<f32>(wx.y, wx.w, wy.y, wy.w) / sw);
    let at = vec4<f32>(b.x + o.x * texel.x, b.x + o.y * texel.x, b.y + o.z * texel.y, b.y + o.w * texel.y);
    let s0 = read_base(at.xz, dark);
    let s1 = read_base(at.yz, dark);
    let s2 = read_base(at.xw, dark);
    let s3 = read_base(at.yw, dark);
    let sx = sw.x / (sw.x + sw.y);
    let sy = sw.z / (sw.z + sw.w);
    return mix(mix(s3, s2, sx), mix(s1, s0, sx), sy);
}

// The wall's broad reflectance for `compensate` to divide by: the lit crop averaged
// over a disc of `radius` canvas heights (golden-angle spiral, Gaussian-ish weights).
// Dividing by the sharp photo put a static negative of every stone, hole and tile
// into the light under the moving copy: two textures, one refusing to move, that
// beat into moiré as the warp slides one over the other. On the wall it only
// cancels at pixel-perfect registration, which a real projector never has. The
// broad version still evens out dark patches and colour areas (robust to a few
// pixels of misalignment) and leaves fine detail moving alone. Taps are weighted
// by the region's mask so sky beside a roofline doesn't brighten a halo along it.
fn wall_broad(uv: vec2<f32>, aspect: f32, radius: f32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0; i < 24; i++) {
        let f = (f32(i) + 0.5) / 24.0;
        let a = f32(i) * 2.3999632;
        let at = uv + vec2<f32>(cos(a) / aspect, sin(a)) * sqrt(f) * radius;
        let w = exp(-2.5 * f) * (0.02 + sample_mask(at));
        sum += read_base(at, 0.0) * w;
        wsum += w;
    }
    return sum / max(wsum, 1e-6);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn hash1(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 311.7) * 43758.5453);
}

fn hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}

// Smooth value noise in [-1, 1].
fn noise1(x: f32) -> f32 {
    let i = floor(x);
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(hash1(i), hash1(i + 1.0), u) * 2.0 - 1.0;
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let z0 = mix(
        mix(hash3(i), hash3(i + vec3<f32>(1.0, 0.0, 0.0)), u.x),
        mix(hash3(i + vec3<f32>(0.0, 1.0, 0.0)), hash3(i + vec3<f32>(1.0, 1.0, 0.0)), u.x), u.y);
    let z1 = mix(
        mix(hash3(i + vec3<f32>(0.0, 0.0, 1.0)), hash3(i + vec3<f32>(1.0, 0.0, 1.0)), u.x),
        mix(hash3(i + vec3<f32>(0.0, 1.0, 1.0)), hash3(i + vec3<f32>(1.0, 1.0, 1.0)), u.x), u.y);
    return mix(z0, z1, u.z) * 2.0 - 1.0;
}

struct Play {
    phi: f32,   // animation angle; fields use it in whole multiples, so a loop closes
    env: f32,   // 0..1 how much of the warp is on right now
    pose: f32,  // -1..1 which way and how far a one-shot jolt goes (parallax's hit)
    prog: f32,  // 0..1 progress since the last hit
    shot: bool, // this frame is a one-shot: ripple sends one ring out instead of a train
};

fn pick3(i: i32, a: f32, b: f32, c: f32) -> f32 {
    if (i <= 0) { return a; }
    if (i == 1) { return b; }
    return c;
}

fn play_signal(mode: i32, speed: f32, band: i32, decay: f32, seed: f32) -> Play {
    let bars = state.time * state.bpm / 240.0;
    let level = pick3(band, state.audio_low, state.audio_mid, state.audio_high);
    let onset = pick3(band, state.onset_low, state.onset_mid, state.onset_high);
    var out = Play(0.0, 1.0, 1.0, 0.0, false);
    let loop_phi = TAU * (bars * speed + seed);
    switch mode {
        // Auto: free-running and irregular, the tempo wanders and the depth swells.
        case 0 {
            let t = bars * speed;
            out.phi = loop_phi + 1.6 * noise1(t * 0.31 + seed * 37.0);
            out.env = 0.65 + 0.35 * noise1(t * 0.53 + seed * 53.0 + 9.0);
            out.pose = noise1(t * 1.1 + seed * 71.0 + 23.0);
        }
        // Loop: exact and periodic, `speed` cycles per bar.
        case 1 {
            out.phi = loop_phi;
            out.pose = sin(loop_phi);
        }
        // Beat: a hit on the musical grid, `speed` hits per bar. Needs no audio.
        case 2 {
            let p = fract(bars * speed + seed);
            out.env = exp(-p * 5.0 / max(decay, 0.05));
            out.phi = TAU * 1.5 * (1.0 - out.env);
            out.pose = out.env;
            out.prog = 1.0 - out.env;
            out.shot = true;
        }
        // Audio: depth follows the band's level, the field keeps drifting at `speed`.
        case 3 {
            out.phi = loop_phi;
            out.env = level;
            out.pose = level;
        }
        // Hit: each onset fires it, and it dies away over `decay`. Raising the
        // envelope to 1/decay stretches its time constant, statelessly.
        case 4 {
            out.env = pow(max(onset, 1e-4), (1.0 + seed * 2.0) / max(decay, 0.05));
            if (onset <= 0.0) { out.env = 0.0; }
            out.phi = TAU * 1.5 * (1.0 - out.env);
            out.pose = out.env;
            out.prog = 1.0 - out.env;
            out.shot = true;
        }
        // Manual: `amount` is the fader, ride it by hand. `speed` still drifts the field.
        default {
            out.phi = loop_phi;
        }
    }
    return out;
}

// Liquid: drifting smooth noise. The orbit in noise space closes the loop.
fn liquid(p: vec2<f32>, pl: Play, amount: f32, scale: f32) -> vec2<f32> {
    let o = vec2<f32>(cos(pl.phi), sin(pl.phi)) * 0.45;
    let w = vec3<f32>(p * scale * 2.2 + o, 0.5 * sin(pl.phi));
    let d = vec2<f32>(noise3(w), noise3(w + vec3<f32>(41.7, 13.3, 7.1)));
    return d * 1.5 * amount * pl.env;
}

// One octave of trip's stream function: noise on a circle `c` through noise space,
// so it comes back to where it started when the loop does.
fn stream(q: vec2<f32>, c: vec2<f32>, z: f32) -> f32 {
    return noise3(vec3<f32>(q + c, z));
}

// The curl of one octave (forward differences, `e` in noise units): flow along the
// stream function's contours, divergence-free, so it swirls without pinching.
fn curl(q: vec2<f32>, c: vec2<f32>, z: f32) -> vec2<f32> {
    let e = 0.04;
    let s0 = stream(q, c, z);
    let sx = stream(q + vec2<f32>(e, 0.0), c, z);
    let sy = stream(q + vec2<f32>(0.0, e), c, z);
    return vec2<f32>(sy - s0, -(sx - s0)) / e;
}

// Trip: the whole surface flows and breathes, the way a wall moves on mushrooms or
// LSD. Four layers, slowest to fastest, all on whole multiples of `phi`:
// - a slow swell in and out around the centre (the breathing);
// - patches that each inflate and deflate on their own (gradient of a broad noise);
// - big lazy eddies (curl noise, so nothing pinches), on coordinates that a broader
//   noise bends first, which is what makes them organic rather than grid-like;
// - a fine crawl on top, smaller and faster, the "textures crawling" part.
// Each octave's travel is weighted to its wavelength, so finer layers stay gentle.
fn trip(p: vec2<f32>, pl: Play, amount: f32, scale: f32, fh: f32) -> vec2<f32> {
    let c1 = vec2<f32>(cos(pl.phi), sin(pl.phi));
    let c2 = vec2<f32>(cos(2.0 * pl.phi + 1.7), sin(2.0 * pl.phi + 1.7));
    let c3 = vec2<f32>(cos(3.0 * pl.phi + 4.1), sin(3.0 * pl.phi + 4.1));
    let s = p * scale * 1.6;

    // Domain warp: a broad, slow noise bends the eddies' coordinates.
    let bend = vec2<f32>(
        stream(s * 0.55, c1 * 0.3, 3.1),
        stream(s * 0.55 + vec2<f32>(17.3, 5.9), -c1 * 0.3, 8.7));
    let q = s + bend * 0.8;

    var d = curl(q, c1 * 0.35, 1.3) * 0.6;
    d += curl(q * 2.3 + vec2<f32>(9.1, 2.7), c2 * 0.45, 5.2) * (0.6 * 0.4 / 2.3);
    d += curl(s * 5.1 + vec2<f32>(3.3, 11.9), c3 * 0.55, 7.7) * (0.6 * 0.2 / 5.1);

    // Patches swelling: the gradient (not the curl) of a broad noise pushes out from
    // its peaks and in toward its troughs, and the peaks drift.
    let e = 0.04;
    let b = s * 0.7 + vec2<f32>(23.0, 31.0);
    let b0 = stream(b, c1 * 0.25, 11.0);
    let swell = vec2<f32>(stream(b + vec2<f32>(e, 0.0), c1 * 0.25, 11.0) - b0,
                          stream(b + vec2<f32>(0.0, e), c1 * 0.25, 11.0) - b0) / e;
    d += swell * 0.25 * sin(pl.phi + 0.8);

    // Breathing: the field of view swells and settles around the centre.
    d += -p / (fh * 0.5) * 0.2 * sin(pl.phi);

    return d * amount * pl.env;
}

// Displacement in canvas-height units. `p` is centred on the warp's centre,
// `fh` the height of its frame (the canvas, or one region), `n` the `angle` direction.
// Warp numbers are stable: retired ones (0 Bulge, 1 Zoom, 2 Swirl, 7 Melt, 11 Shake)
// keep their gaps in the descriptor's options, and a show saved with one plays Liquid.
fn field(warp: i32, p: vec2<f32>, pl: Play, amount: f32, scale: f32, fh: f32, n: vec2<f32>, lum: f32) -> vec2<f32> {
    let side = vec2<f32>(-n.y, n.x);
    let r = length(p);
    switch warp {
        // Wobble: jelly, two crossed pairs of sines.
        case 3 {
            let f = TAU * scale;
            let dx = sin(p.y * f + pl.phi) + 0.5 * sin(p.y * f * 1.7 - pl.phi * 2.0 + 1.3);
            let dy = cos(p.x * f * 1.3 - pl.phi + 0.7) + 0.5 * sin(p.x * f * 2.1 + pl.phi * 2.0);
            return vec2<f32>(dx, dy) * 0.67 * amount * pl.env;
        }
        // Wave: two sines rolling along `angle` in opposite directions (the second at
        // a golden-ratio wavelength, so they never lock into a standing wave),
        // displacing across it. One travelling sine made the whole surface's texture
        // read as sliding along `angle`; two opposed ones cancel that drift.
        case 4 {
            let x = dot(p, n) * TAU * scale * 1.5;
            let s = sin(x - pl.phi) + 0.618 * sin(x * 1.618 + pl.phi * 2.0 + 1.3);
            return side * s * 0.62 * amount * pl.env;
        }
        // Ripple: rings from the centre. A hit sends one ring out; otherwise a train.
        case 5 {
            // p / (r + 0.08): the rings' direction fades out at the very centre, no pinch.
            let u = p / (r + 0.08);
            if (pl.shot) {
                let x = (r - pl.prog * 1.5 * fh) * scale;
                return u * sin(x * 28.0) * exp(-x * x * 40.0) * amount * 1.2 * pl.env;
            }
            return u * sin(r * TAU * scale * 3.0 - pl.phi) / (1.0 + 2.0 * r) * amount * 0.7 * pl.env;
        }
        // Slices: bands across the surface slide along `angle`, each at its own phase.
        case 8 {
            let band = floor(dot(p, side) * scale * 12.0);
            let h = hash1(band + 0.37);
            let shift = sin(pl.phi + h * TAU) * mix(0.35, 1.0, hash1(band + 7.11));
            return n * shift * amount * 2.0 * pl.env;
        }
        // Blocks: a grid of panels, each pushing in and out around its own centre.
        case 9 {
            let cells = scale * 5.0;
            let cell = floor(p * cells);
            let h = hash1(cell.x * 13.0 + cell.y * 91.0 + 0.17);
            let local = p - (cell + 0.5) / cells;
            let pulse = 0.5 + 0.5 * sin(pl.phi + h * TAU);
            return -local * clamp(amount * 9.0 * pulse * pl.env, 0.0, 0.9);
        }
        // Parallax without a depth map: brightness stands in for depth, near things
        // slide further. (With one, `effect` calls `depth_parallax` instead.)
        case 10 {
            return parallax_view(pl, n) * lum * amount * 1.5 * pl.env;
        }
        case 12 {
            return trip(p, pl, amount, scale, fh);
        }
        // Liquid (6), and every retired number.
        default {
            return liquid(p, pl, amount, scale);
        }
    }
}

// Parallax's camera move: the view orbits; a hit jolts it along `angle` instead.
fn parallax_view(pl: Play, n: vec2<f32>) -> vec2<f32> {
    if (pl.shot) {
        return n * pl.pose;
    }
    return vec2<f32>(cos(pl.phi), sin(pl.phi));
}

// How far a point at nearness `t` (0 farthest .. 1 nearest) travels, -1..1 at the
// default dials: `focus` stays put, nearer things move with the view at `near`,
// farther ones against it at `far` (0 freezes that side: the foreground bushes, say).
fn depth_response(t: f32, focus: f32, near: f32, far: f32) -> f32 {
    let delta = t - focus;
    return delta * select(far, near, delta > 0.0) * 2.0;
}

// The depth map at `uv`, averaged over a ring of `radius` (canvas heights) when that
// is > 0. MoGe resolves single roof tiles; parallax over that relief shifts each
// tile on its own and the pattern beats into moiré, so travel wants the shape only.
fn smooth_depth(uv: vec2<f32>, radius: f32, aspect: f32) -> f32 {
    var sum = sample_depth(uv);
    if (radius <= 0.0) {
        return sum;
    }
    for (var i = 0; i < 8; i++) {
        let a = f32(i) * TAU / 8.0 + 0.39;
        let r = radius * (0.5 + 0.5 * f32(i & 1));
        sum += sample_depth(uv + vec2<f32>(cos(a) / aspect, sin(a)) * r);
    }
    return sum / 9.0;
}

// Parallax over the show's depth map (`sample_depth`, show setup's MoGe-3 run): each
// point slides along `travel` by `depth_response`. Solved backwards, src = uv −
// travel · response(src), by a few fixed-point steps, so at an edge between near and
// far the near side covers the far one instead of the edge stretching. The map's
// valid surface spans 0.04..1 and no surface (sky) is 0: both rescale to 0..1, so sky
// is the farthest thing there is.
fn depth_parallax(uv: vec2<f32>, travel: vec2<f32>, aspect: f32, focus: f32, near: f32, far: f32, radius: f32) -> vec2<f32> {
    var d = vec2<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let z = smooth_depth(uv + d / vec2<f32>(aspect, 1.0), radius, aspect);
        let t = clamp((z - 0.04) / 0.96, 0.0, 1.0);
        d = -travel * depth_response(t, focus, near, far);
    }
    return d;
}

// Luma with the photo's grain gone. Parallax turns luma into travel, so per-pixel
// noise would scatter the pixels.
fn blurred_luma(uv: vec2<f32>, aspect: f32, dark: f32) -> f32 {
    var sum = 0.0;
    for (var i = 0; i < 8; i++) {
        let a = f32(i) * TAU / 8.0;
        let radius = 0.006 + 0.012 * f32(i & 1);
        sum += luma(read_base(uv + vec2<f32>(cos(a) / aspect, sin(a)) * radius, dark));
    }
    return sum / 8.0;
}

// `edges`: the photo's outlines, amplified. An unsharp mask on brightness, multiplied
// in so black stays black and the hue holds, and relative so a dark crack counts as
// much as a bright one. Nothing extra is read at 0.
fn amplify_edges(c: vec3<f32>, uv: vec2<f32>, aspect: f32, dark: f32, edges: f32) -> vec3<f32> {
    if (edges <= 0.0) {
        return c;
    }
    var sum = 0.0;
    for (var i = 0; i < 6; i++) {
        let a = f32(i) * TAU / 6.0;
        let radius = 0.003 + 0.003 * f32(i & 1);
        sum += luma(read_base(uv + vec2<f32>(cos(a) / aspect, sin(a)) * radius, dark));
    }
    let around = sum / 6.0;
    let detail = (luma(c) - around) / max(around, 0.03);
    return c * clamp(1.0 + edges * detail, 0.0, 4.0);
}

// A hue turn that keeps brightness (YIQ, as `hueShift`).
fn rotate_hue(c: vec3<f32>, a: f32) -> vec3<f32> {
    let y = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    let i = dot(c, vec3<f32>(0.596, -0.274, -0.322));
    let q = dot(c, vec3<f32>(0.211, -0.523, 0.312));
    let ca = cos(a);
    let sa = sin(a);
    let i2 = i * ca - q * sa;
    let q2 = i * sa + q * ca;
    return max(vec3<f32>(
        y + 0.956 * i2 + 0.621 * q2,
        y - 0.272 * i2 - 0.647 * q2,
        y - 1.106 * i2 + 1.703 * q2,
    ), vec3<f32>(0.0));
}

// The base's edit knobs, on the way out, so they shape what the wall receives.
fn grade(c: vec3<f32>, contrast: f32, hue: f32, saturation: f32, black: f32, gain: f32) -> vec3<f32> {
    let shaped = rotate_hue(pow(max(c, vec3<f32>(0.0)), vec3<f32>(contrast)), hue);
    let coloured = max(mix(vec3<f32>(luma(shaped)), shaped, saturation), vec3<f32>(0.0));
    let lit = coloured * gain;
    return max(lit - vec3<f32>(black), vec3<f32>(0.0)) / max(1.0 - black, 0.05);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let warp = i32(f_param(0u) + 0.5);
    let amount = f_param(1u);
    let scale = max(f_param(2u), 0.05);
    let angle = f_param(3u) / 360.0 * TAU;
    let centre = vec2<f32>(f_param(4u), f_param(5u));
    let together = f_param(6u) > 0.5;
    let pin = f_param(7u);
    let stagger = f_param(8u);
    let mode = i32(f_param(9u) + 0.5);
    let speed = f_param(10u);
    let band = i32(f_param(11u) + 0.5);
    let decay = f_param(12u);
    let wall_colour = f_param(13u);
    let dark = f_param(14u);
    let compensate = f_param(15u);
    let comp_blur = f_param(16u);
    let rest_light = f_param(17u);
    let shade = f_param(18u);
    let edges = f_param(19u);
    let hue = f_param(20u) / 360.0 * TAU;
    let saturation = f_param(21u);
    let contrast = f_param(22u);
    let black = f_param(23u);
    let gain = f_param(24u);
    let focus = f_param(25u);
    let near = f_param(26u);
    let far = f_param(27u);
    let smooth_r = f_param(28u);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let pl = play_signal(mode, speed, band, decay, region_seed() * stagger);

    // The frame the warp lives in: the canvas when several regions move as one
    // surface (so the field runs continuously across their borders), else its region.
    var frame = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    if (!together || region_count() == 1u) {
        frame = region_bbox();
    }
    let size = max(frame.zw - frame.xy, vec2<f32>(1e-4));
    let fh = size.y;
    let p = (uv - (frame.xy + centre * size)) * vec2<f32>(aspect, 1.0);

    let plain_rest = read_base_smooth(uv, dark);
    let n = vec2<f32>(cos(angle), sin(angle));
    let real_depth = warp == 10 && depth_bound();
    var depth_lum = luma(plain_rest);
    if (warp == 10 && !real_depth) {
        depth_lum = depth_response(sqrt(blurred_luma(uv, aspect, dark)), focus, near, far);
    }
    var raw = field(warp, p, pl, amount, scale, fh, n, depth_lum);
    if (real_depth) {
        raw = depth_parallax(uv, parallax_view(pl, n) * amount * 1.5 * pl.env, aspect, focus, near, far, smooth_r);
    }

    // Pin: travel fades out toward the frame's edge, so the outline stays attached.
    var hold = 1.0;
    if (pin > 0.0) {
        let e = min(uv - frame.xy, frame.zw - uv) * vec2<f32>(aspect, 1.0);
        hold = smoothstep(0.0, pin, min(e.x, e.y));
    }

    // Fake relief: where the warp magnifies the surface reads as closer and brighter,
    // where it squeezes as a crease. From the unpinned field's slope, or the pin's own
    // ramp would draw a bevel around the frame. Stay in uniform control flow up to
    // here (no early return): the derivatives need it.
    let spread = (dpdx(raw.x) + dpdy(raw.y)) * state.resolution.y;
    let relief = clamp(1.0 - shade * hold * spread, 0.35, 2.0);

    let src = uv + raw * hold / vec2<f32>(aspect, 1.0);
    let rest = amplify_edges(plain_rest, uv, aspect, dark, edges);
    var moved = amplify_edges(read_base_smooth(src, dark), src, aspect, dark, edges);
    // One region's warp never drags in what's outside it (sky behind a wall): those
    // reads stay at rest. Across regions moving as one surface it would cut seams.
    if (!together || region_count() == 1u) {
        moved = mix(rest, moved, sample_mask(src));
    }

    // What the wall is: always the lit crop if there is one, so at `lit_dark` 1 the
    // wall ends up looking like the dark photo. Never with the edges, or dividing
    // would cancel them. A floor tied to luma stops a saturated wall blowing up its
    // weak channels (and a void dividing by nothing). Blurred by `comp_blur` (see
    // `wall_broad`): only the wall's broad reflectance is divided out.
    var wall = plain_rest;
    if (compensate > 0.0 && comp_blur > 0.0) {
        wall = wall_broad(uv, aspect, comp_blur);
    } else if (dark > 0.0) {
        wall = read_base_smooth(uv, 0.0);
    }
    let floor_c = vec3<f32>(0.015 + 0.25 * luma(wall));
    let brightness = vec3<f32>(max(max(wall.r, wall.g), wall.b));
    let divisor = max(mix(wall, brightness, wall_colour), floor_c);
    let flat_rest = rest / divisor;
    let flat_moved = moved / divisor;
    let light = grade(mix(moved, flat_moved, compensate), contrast, hue, saturation, black, gain) * relief;
    let idle = grade(mix(rest, flat_rest, compensate), contrast, hue, saturation, black, gain);

    // `rest_light` 0: only what the warp changed gets light (a still wall stays dark).
    // 1: the whole surface stays lit. Either way rolled off, never clipped, hue kept.
    let out = mix(max(light - idle, vec3<f32>(0.0)), light, rest_light);
    let peak = max(max(out.r, out.g), out.b);
    let final_c = out / max(1.0, peak);
    return vec4<f32>(final_c, min(peak, 1.0)) * mask;
}
