// heat — thermal-camera false colour from the clip's brightness.
// Library clip effect (gig F1, Resolume's Heat). Audio: drive `offset`.
//
// Luma (gamma-encoded) → black · indigo · magenta · orange · yellow ·
// white. `offset` and `cycle` scroll the palette; `palette` morphs through
// six ramps in a loop (0 = that thermal one). The result is scaled by a ramp
// on the source luma so dark stays dark whatever the palette does.
//
// Surface (the map trio): Mask / Reveal gate the light by the picked map;
// Tint pushes the palette hotter where the map is white (a full turn at 1);
// Wall swaps the clip's brightness for the map's, so the clip's light shows
// a thermal image of the wall itself (on `surface_soft`).

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// One 6-stop ramp, always from black (stop 0), so dark stays dark.
fn ramp(t: f32, k1: vec3<f32>, k2: vec3<f32>, k3: vec3<f32>, k4: vec3<f32>, k5: vec3<f32>) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0) * 5.0;
    if (x < 1.0) { return k1 * x; }
    if (x < 2.0) { return mix(k1, k2, x - 1.0); }
    if (x < 3.0) { return mix(k2, k3, x - 2.0); }
    if (x < 4.0) { return mix(k3, k4, x - 3.0); }
    return mix(k4, k5, x - 4.0);
}

const PALETTES: u32 = 6u;

fn ramp_n(p: u32, t: f32) -> vec3<f32> {
    switch p {
        // Ember: maroon, rust, amber, gold, cream.
        case 1u { return ramp(t, vec3<f32>(0.25, 0.02, 0.0), vec3<f32>(0.7, 0.1, 0.0), vec3<f32>(1.0, 0.42, 0.0), vec3<f32>(1.0, 0.78, 0.3), vec3<f32>(1.0, 0.97, 0.85)); }
        // Acid: deep teal, green, lime, yellow, pale yellow.
        case 2u { return ramp(t, vec3<f32>(0.0, 0.14, 0.12), vec3<f32>(0.0, 0.6, 0.25), vec3<f32>(0.5, 1.0, 0.0), vec3<f32>(1.0, 1.0, 0.25), vec3<f32>(1.0, 1.0, 0.85)); }
        // Ice: navy, blue, azure, pale cyan, white.
        case 3u { return ramp(t, vec3<f32>(0.0, 0.03, 0.3), vec3<f32>(0.0, 0.25, 0.85), vec3<f32>(0.0, 0.7, 1.0), vec3<f32>(0.6, 0.95, 1.0), vec3<f32>(1.0, 1.0, 1.0)); }
        // Neon: navy, cyan, violet, hot pink, pale pink.
        case 4u { return ramp(t, vec3<f32>(0.0, 0.08, 0.4), vec3<f32>(0.0, 0.7, 0.9), vec3<f32>(0.6, 0.2, 1.0), vec3<f32>(1.0, 0.25, 0.7), vec3<f32>(1.0, 0.88, 0.95)); }
        // Rainbow: blue, cyan, green, yellow, red.
        case 5u { return ramp(t, vec3<f32>(0.1, 0.0, 0.9), vec3<f32>(0.0, 0.85, 0.9), vec3<f32>(0.1, 1.0, 0.1), vec3<f32>(1.0, 0.9, 0.0), vec3<f32>(1.0, 0.12, 0.08)); }
        // Thermal (the original): indigo, magenta, orange, yellow, white.
        default { return ramp(t, vec3<f32>(0.06, 0.0, 0.35), vec3<f32>(0.6, 0.0, 0.55), vec3<f32>(1.0, 0.25, 0.05), vec3<f32>(1.0, 0.85, 0.1), vec3<f32>(1.0, 1.0, 1.0)); }
    }
}

// `sel` walks the ramps in a loop: whole numbers are the pure ramps, in
// between is a straight blend of the two neighbours, and PALETTES wraps to 0.
fn palette(t: f32, sel: f32) -> vec3<f32> {
    let n = f32(PALETTES);
    let s = sel - floor(sel / n) * n;
    let a = u32(s) % PALETTES;
    let f = s - floor(s);
    let ca = ramp_n(a, t);
    if (f <= 0.0) { return ca; }
    return mix(ca, ramp_n((a + 1u) % PALETTES, t), f);
}

// Mask and Reveal, the shared map modes; 1 for this effect's own modes.
fn map_gate(mode: u32, f: f32, amount: f32) -> f32 {
    if (mode == 0u) { return mix(1.0, f, amount); }
    if (mode == 1u) { return smoothstep(amount - 0.1, amount, f); }
    return 1.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let contrast = f_param(0u);
    let offset = f_param(1u);
    let amount = clamp(f_param(4u), 0.0, 1.0);
    let gain = f_param(5u);
    let map_mode = u32(f_param(7u) + 0.5);
    let map_amount = clamp(f_param(8u), 0.0, 1.0);

    let c = fx_in(uv);
    let straight = c.rgb / max(c.a, 1e-4);
    let l = sqrt(max(dot(straight, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
    // `cycle` (palette turns per bar) is integrated in bars, so riding it never jumps.
    let scroll = i_param(2u);
    // Mirrored repeat (0→1→0 over 2) scrolls with no hard wrap seam and is
    // the identity on [0, 1], so offset 0 / cycle 0 is the plain ramp.
    let t = (l - 0.5) * contrast + 0.5 + offset + scroll;
    var pt = 1.0 - abs(fract(t * 0.5) * 2.0 - 1.0);
    var gate = 1.0;
    if (map_amount > 0.0) {
        let f = conditioning_field(u32(f_param(6u) + 0.5), uv, 0.0);
        gate = map_gate(map_mode, f, map_amount);
        if (map_mode >= 2u) {
            // Tint: hotter by up to a full turn. Wall: the map's brightness for the clip's.
            var t2 = t + f * map_amount;
            if (map_mode == 3u) {
                t2 = mix(t, (f - 0.5) * contrast + 0.5 + offset + scroll, map_amount);
            }
            pt = 1.0 - abs(fract(t2 * 0.5) * 2.0 - 1.0);
        }
    }
    let hot = palette(pt, f_param(3u));
    let lit = smoothstep(0.02, 0.2, l);
    let rgb = mix(straight, hot * lit, amount) * c.a;
    let out = vec4<f32>(rgb, c.a) * (mask * gain * gate);
    return out;
}
