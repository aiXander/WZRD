// aurora — a generator: curtains of northern light hanging in each region. Up to three
// ribbons at different heights, each a folded sheet: where it folds back on itself it
// burns brighter, fine rays stream up from a sharp lower edge, and the light climbs from
// green through teal to violet as it thins. Fitted to each region's own box, so a tower
// gets tall curtains and a wall a long low one; `region_seed` keeps copies apart.
// Audio: `audio` (a low-band kick runs a bright pulse along the curtains; the mid band
// makes them shimmer; 0 = none).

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
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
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

// 1D value noise, 0..1.
fn n1(x: f32) -> f32 {
    let i = floor(x); let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(hash22(vec2<f32>(i, 3.0)).x, hash22(vec2<f32>(i + 1.0, 3.0)).x, u);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let height = f_param(0u);
    let reach = f_param(1u);
    let ribbons = i32(f_param(2u) + 0.5);
    let rays = f_param(3u);
    let fold = f_param(4u);
    let speed = f_param(5u);
    let hue = f_param(6u);
    let audio = f_param(7u);
    let gain = f_param(8u);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let b = region_bbox();
    let span = max(b.w - b.y, 1e-3);
    let y = (b.w - uv.y) / span;                 // 0 at the region's foot, 1 at its top
    let x = (uv.x - b.x) * aspect / span;
    let t = (state.time * speed) % 4096.0;
    let seed = region_seed() * 17.0;

    // A kick: a pulse runs out along the curtains from the region's centre, both ways.
    let cx = (region_centroid().x - b.x) * aspect / span;
    let kick = state.onset_low * audio;
    let shimmer = 1.0 + 0.5 * state.audio_mid * audio;

    var col = vec3<f32>(0.0);
    for (var k = 0; k < 3; k = k + 1) {
        if (k >= ribbons) { break; }
        let fk = f32(k);
        let sk = seed + fk * 7.31;
        let side = select(1.0, -1.0, (k & 1) == 1);
        let X = x + side * t * 0.025;

        // The fold: the sheet's coordinate along itself. Where du/dx nears 0 the sheet
        // doubles back and we see it edge-on, so it burns brighter there.
        let ph1 = X * 2.1 + t * 0.13 + sk;
        let ph2 = X * 4.7 - t * 0.21 + sk * 1.3;
        let u = X + fold * (0.25 * sin(ph1) + 0.11 * sin(ph2));
        let du = 1.0 + fold * (0.525 * cos(ph1) + 0.517 * cos(ph2));
        let edge_on = clamp(0.7 / max(abs(du), 0.3), 0.5, 2.2);

        // Lower edge: a wandering line, higher ribbons further back and fainter.
        // It sweeps in long S-curves, and the sheet starts and stops: gaps between curtains.
        let yb = height * (0.16 + 0.24 * fk) + 0.2 * sin(X * 1.9 + t * 0.06 + sk * 2.1)
               + 0.08 * (n1(u * 1.4 + sk + t * 0.04) - 0.5);
        let present = smoothstep(0.12, 0.42, n1(u * 0.8 + sk * 3.0 - t * 0.03));
        if (present <= 0.0) { continue; }
        let d = y - yb;
        if (d < -0.05) { continue; }

        // Rays: fine vertical streaks that drift along the sheet.
        let r = n1(u * 38.0 + sk + t * 0.35) * 0.6 + n1(u * 97.0 + sk * 2.0 - t * 0.6) * 0.4;
        let ray = smoothstep(0.25, 0.95, r);
        let reach_k = reach * (0.45 + 0.9 * ray) * (1.0 - 0.18 * fk);
        let dd = max(d, 0.0);
        let up = smoothstep(-0.014, 0.003, d) * exp(-dd * 2.6 / max(reach_k, 0.02));
        let body = max(up - 0.03, 0.0) * mix(1.0, 0.15 + 1.4 * ray, rays);
        // A thin pinkish rim under the brightest stretches, as real curtains have.
        let rim = exp(-(d + 0.006) * (d + 0.006) * 30000.0) * 0.35 * smoothstep(1.2, 2.5, edge_on);

        // Brightness waves travel along the curtain, plus the kick's pulse.
        let wave = 0.35 + 0.65 * smoothstep(0.2, 0.85, n1(u * 2.2 - t * 0.45 + sk));
        let pd = abs(u - cx) - state.beat_phase * 1.4;
        let pulse = exp(-pd * pd * 30.0) * kick;
        let energy = (wave + pulse * 1.5) * shimmer * edge_on * present / (1.0 + 0.5 * fk);

        let h = clamp(dd / max(reach_k, 0.02), 0.0, 1.0);
        let c = oklch(0.86 - 0.24 * h, 0.15 + 0.03 * h, 2.5 + hue + 2.9 * h * h);
        col += c * body * energy * 1.5 + oklch(0.7, 0.14, 0.2 + hue) * rim * energy;
    }
    col = vec3<f32>(1.0) - exp(-col);
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
