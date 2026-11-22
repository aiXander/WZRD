// goboLight: patterned light thrown across the room from a moving lamp, the way sun
// falls through blinds, a window, leaves or a pierced screen. The pattern sits on a plane
// in front of the wall, so it slides as the lamp travels, and the wall's depth map is a
// height field: things that stand off the wall catch the pattern shifted (parallax) and
// cast soft shadows into it.
//
// Floats: 0 pattern, 1 speed (orbits/min, integrated), 2 position, 3 angle, 4 scale,
// 5 soft, 6 drift (integrated), 7 relief, 8 shadow, 9 pool, 10 fill, 11 react, 12 gain,
// 13-15 the surface-map trio. Colours: 0 light, 1 fill.

#import light
#import maps
#import noise

const TAU: f32 = 6.2831853;
const STEPS: i32 = 10;
const GOBO_Z: f32 = 0.55;          // how far the pattern plane hangs off the wall

fn band(x: f32, lo: f32, hi: f32, pen: f32) -> f32 {
    return smoothstep(lo - pen, lo + pen, x) * (1.0 - smoothstep(hi - pen, hi + pen, x));
}

// The pattern's light at q (square units), 0..1. `pen` is the penumbra in pattern cells.
fn gobo(kind: u32, q0: vec2<f32>, s: f32, pen: f32, ph: f32) -> f32 {
    let q = q0 / s;
    if (kind == 0u) {                        // Blinds: slats that open and close in a slow wave
        let row = floor(q.y * 2.5);
        let f = fract(q.y * 2.5);
        let open = 0.5 + 0.32 * sin(ph * TAU + row * 0.35);
        return band(f, 0.5 - open * 0.5, 0.5 + open * 0.5, pen * 2.5 + 0.02);
    }
    if (kind == 1u) {                        // Window: tall panes in groups, wall between them
        let g = q * vec2<f32>(1.6, 1.0);
        let c = floor(g);
        let f = fract(g);
        let pane = band(f.x, 0.07, 0.93, pen * 1.6 + 0.01) * band(f.y, 0.05, 0.95, pen + 0.01);
        let gx = c.x - floor(c.x / 4.0) * 4.0;
        let gy = c.y - floor(c.y / 4.0) * 4.0;
        return pane * select(0.0, 1.0, gx < 2.5 && gy < 2.5);
    }
    if (kind == 2u) {                        // Dapple: sun through moving leaves
        let wind = vec2<f32>(ph * 1.3, sin(ph * TAU * 0.5) * 0.25);
        let n1 = vnoise(q * 1.6 + wind);
        let n2 = vnoise(q * 3.7 - wind * 1.7 + vec2<f32>(7.3, 1.9));
        let n = n1 * 0.62 + n2 * 0.38;
        // Gaps in the canopy let the sun through as overlapping round spots (each gap
        // is a pinhole image of the sun), and the widest gaps as open patches.
        let w1 = worley(q * 2.2 + wind * 0.8).x;
        let w2 = worley(q * 4.6 - wind * 1.1 + vec2<f32>(3.1, 5.7)).x;
        let spots = max(1.0 - smoothstep(0.3 - pen, 0.34 + pen, w1),
                        0.85 * (1.0 - smoothstep(0.27 - pen, 0.32 + pen, w2)));
        let open = smoothstep(0.62 - pen, 0.67 + pen, n);
        return max(spots * smoothstep(0.36, 0.5, n), open);
    }
    // Lattice: a pierced screen of eight-point stars and small rounds
    let r = vec2<f32>(q.x + q.y, q.x - q.y) * 1.4;
    let f = abs(fract(r) - 0.5);
    // An eight-point star: a square and the same square turned 45 degrees.
    let sq = 1.0 - smoothstep(0.23 - pen, 0.23 + pen, max(f.x, f.y));
    let dia = max(sq, 1.0 - smoothstep(0.325 - pen, 0.325 + pen, f.x + f.y));
    let rnd = 1.0 - smoothstep(0.1 - pen, 0.1 + pen, length(f - vec2<f32>(0.5)));
    return max(dia, rnd);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let kind = u32(f_param(0u) + 0.5);
    let position = f_param(2u);
    let angle = max(f_param(3u), 0.05);
    let scale = max(f_param(4u), 0.02);
    let soft = clamp(f_param(5u), 0.0, 1.0);
    let relief = max(f_param(7u), 0.001);
    let shadow = clamp(f_param(8u), 0.0, 1.0);
    let pool = max(f_param(9u), 0.05);
    let fill = f_param(10u);
    let react = f_param(11u);
    let gain = f_param(12u);

    let a = state.resolution.x / state.resolution.y;
    let w = (i_param(1u) / 60.0 + position) * TAU;
    // The lamp's direction: it circles the wall's axis, `angle` up from grazing.
    let tdir = vec2<f32>(cos(w), sin(w)) / angle;             // tan of the lean, per axis
    let l = normalize(vec3<f32>(tdir, 1.0));

    let depth = surface_depth(uv, 0.0);
    let p = vec3<f32>(uv.x * a, 1.0 - uv.y, depth * relief);
    var n = surface_normal(uv, 0.004);
    n = normalize(vec3<f32>(n.xy * (1.0 + 10.0 * relief), n.z));
    let facing = clamp(dot(n, l) / max(l.z, 0.05), 0.0, 1.8);

    // Every point on one ray of light shows the same spot of the pattern.
    let q = p.xy + tdir * (GOBO_Z - p.z);
    let ph = i_param(6u);
    let pen = 0.01 + 0.12 * soft;
    var lit = gobo(kind, q - vec2<f32>(a * 0.5, 0.5), scale, pen, ph);

    // The beam: a round pool that travels with the lamp.
    let centre = vec2<f32>(a * 0.5, 0.5) + tdir * 0.12;
    let dc = length(p.xy - centre);
    lit *= 1.0 - smoothstep(pool * 0.7, pool, dc);

    // Cast shadows: march the height field toward the lamp.
    var shade = 1.0;
    if (shadow > 0.0 && lit > 0.002) {
        let frame = floor(state.time * 60.0) % 64.0;
        let jit = blue_noise(uv * state.resolution.xy + vec2<f32>(frame * 17.0, frame * 29.0)).x;
        let sk = 0.15 + 0.8 * soft;
        for (var i = 0; i < STEPS; i++) {
            let dz = (relief - p.z) * (f32(i) + jit) / f32(STEPS);
            let xy = p.xy + tdir * dz;
            let quv = vec2<f32>(xy.x / a, 1.0 - xy.y);
            if (quv.x < 0.0 || quv.x > 1.0 || quv.y < 0.0 || quv.y > 1.0) { break; }
            let h = surface_depth(quv, 0.0) * relief;
            let x = (h - p.z - dz) / max(dz, 0.003);
            shade = min(shade, 1.0 - smoothstep(-sk, sk * 0.25 + 0.02, x));
            if (shade < 0.004) { break; }
        }
        shade = mix(1.0, shade, shadow);
    }

    let swell = 1.0 + react * (0.25 * state.audio_low + 0.5 * state.onset_low);
    let ca = c_param(0u).rgb;
    let cb = c_param(1u).rgb;
    let direct = lit * shade * facing;
    var col = ca * ca * direct * swell * 1.2;
    // The second colour fills what the lamp leaves dark inside its pool.
    col += cb * cb * fill * fill * 0.35 * (1.0 - min(direct, 1.0)) * (1.0 - smoothstep(pool * 0.7, pool, dc));
    col = surface_trio(col, uv, 13u);
    let f = finish(col, mask, gain);
    return vec4<f32>(dither(f.rgb, uv), f.a);
}
