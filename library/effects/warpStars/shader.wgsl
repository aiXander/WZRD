// warpStars — a generator: a hyperspace starfield pouring out of each region. Stars are
// born near the centre, accelerate outward and stretch into streaks as they pass the
// viewer, so a flat wall reads as a tunnel. Each region gets its own vanishing point
// (its centroid, moved with `x`/`y`), so a row of windows becomes a row of tunnels.
// Audio: `audio` (a low-band kick stretches every streak into a warp jump, the high band
// brightens; 0 = none). The surge is an envelope, never a rate, so it can't jump.

const TAU: f32 = 6.2831853;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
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
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// One layer of stars: the canvas cut into `sectors` wedges round the centre, one star per
// wedge. z runs 0 (far) → 1 (at the viewer); seen radius grows as 1/(1 - z). `px` is one
// projector pixel in the same units as `r`.
fn star_layer(r: f32, ang: f32, sectors: f32, t: f32, salt: f32, stretch: f32, px: f32, hue: f32, tint: f32) -> vec3<f32> {
    let s = (ang / TAU + 0.5) * sectors;
    let id = floor(s);
    let h = hash22(vec2<f32>(id, salt));
    let h2 = hash22(vec2<f32>(id + 913.0, salt));
    // Stars sit inside their wedge with margin, so a streak never crosses into the next.
    let lateral = abs(fract(s) - (0.2 + 0.6 * h.x)) * (TAU / sectors) * r;
    let z = fract(h.y + t * (0.55 + 0.9 * h2.x));
    // Each star's own distance from the axis: they are born across the whole middle, not
    // in one ring, and the near ones sweep past the edges first.
    let off = 0.01 + 0.17 * h2.y * h2.y;
    let head = off / max(1.04 - z, 0.04);
    let z_tail = max(z - stretch * (0.03 + 0.12 * z * z), 0.0);
    let tail = off / max(1.04 - z_tail, 0.04);
    if (r > head + 2.0 * px || r < tail - 2.0 * px) { return vec3<f32>(0.0); }
    let along = clamp((r - tail) / max(head - tail, 1e-4), 0.0, 1.0);
    let width = (0.5 + 2.2 * z * z) * px;
    let line = 1.0 - smoothstep(width * 0.5, width * 0.5 + 1.2 * px, lateral);
    let tip = 1.0 - smoothstep(head - px, head + px, r);
    let fade_in = smoothstep(0.0, 0.25, z);
    let bright = (0.12 + 1.6 * z * z) * fade_in * line * tip * along * along;
    let c = oklch(0.92, tint * (0.04 + 0.11 * h.x), hue + (h.x - 0.5) * 1.8);
    return c * bright;
}

// ── The surface-map trio: f_param 9 map (catalog index), 10 mode, 11 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DELAY: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(9u) + 0.5), uv, blur);
}
// The field's rise over `e` canvas heights rightward and downward (one-sided, three
// reads at blur `e`), and the field itself in z.
fn sm_slope(uv: vec2<f32>, e: f32) -> vec3<f32> {
    let f0 = sm_field(uv, e);
    let fx = sm_field(uv + vec2<f32>(e * state.resolution.y / max(state.resolution.x, 1.0), 0.0), e);
    let fy = sm_field(uv + vec2<f32>(0.0, e), e);
    return vec3<f32>(fx - f0, fy - f0, f0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let density = f_param(0u);
    let speed = f_param(1u);
    let stretch = f_param(2u);
    let ox = f_param(3u);
    let oy = f_param(4u);
    let hue = f_param(5u);
    let tint = f_param(6u);
    let audio = f_param(7u);
    let gain = f_param(8u);
    let sm_mode = u32(f_param(10u) + 0.5);
    let sm_amt = clamp(f_param(11u), 0.0, 1.0);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let b = region_bbox();
    let centre = region_centroid() + vec2<f32>(ox * (b.z - b.x), oy * (b.w - b.y));
    var d = (uv - centre) * vec2<f32>(aspect, 1.0);
    // ∫ speed dt (descriptor `integrate`): riding `speed` never jumps the flight.
    var t = (i_param(1u) * 0.35) % 4096.0;
    // The map: one read (Mask, Reveal, Delay) or three (Warp's slope), none at amount 0.
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let sl = sm_slope(uv, 0.03);
            d -= sl.xy * (0.12 * sm_amt);
        } else {
            sm_f = sm_field(uv, select(0.004, 0.02, sm_mode == M_DELAY));
            if (sm_mode == M_DELAY) {
                t += sm_f * 0.5 * sm_amt;
            }
        }
    }
    let r = length(d);
    let ang = atan2(d.y, d.x);
    let px = 1.0 / max(state.resolution.y, 1.0);
    let salt = floor(region_seed() * 1000.0);

    let surge = stretch * (1.0 + 2.5 * state.onset_low * audio);
    let n = max(density, 0.05);
    var col = star_layer(r, ang, round(70.0 * n), t, salt, surge, px, hue, tint)
            + star_layer(r, ang, round(113.0 * n), t * 0.8 + 0.37, salt + 1.0, surge, px, hue, tint)
            + star_layer(r, ang, round(181.0 * n), t * 0.65 + 0.71, salt + 2.0, surge, px, hue, tint);
    col *= 1.0 + 0.6 * state.audio_high * audio;
    col = vec3<f32>(1.0) - exp(-col * 1.4);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
