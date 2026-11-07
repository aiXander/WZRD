// outlineShatter — a generator: the wall's region outlines (and a little of its line
// drawing) as thin light, cut into glass shards wherever the outlines run. Shards break
// loose on their own staggered beat and on every kick: each flies off by its own vector
// and the R, G and B copies of the drawing fly different distances, so the architecture
// shatters into chromatic fragments along its outlines and snaps back. The cracks
// between moving shards glow. Intact, it is a quiet outline drawing.
//
// Dials (f_param): 0 shard, 1 reach, 2 spread, 3 split, 4 idle, 5 rate, 6 cracks,
// 7 detail, 8 burst, 9 drive, 10 source (a map), 11 gain, 12–14 the surface-map trio.
// Colours: 0 ink, 1 split_a, 2 split_b.
//
// Flash safety: shards break on their own staggered phases (no global sync); a kick
// moves thin lines, it adds little light.

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn h3(a: u32, b: u32, c: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(a, b, c))) * 2.3283064e-10;
}
fn cell_u(v: f32) -> u32 { return u32(i32(floor(v)) + 1048576); }

fn drawing(u: vec2<f32>, detail: f32) -> f32 {
    var l = conditioning_field(u32(f_param(10u) + 0.5), u, 0.0);
    if (detail > 0.0) { l = max(l, detail * conditioning(MAP_LINEART_XDOG, u, 0.0).r); }
    return l;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let shard = max(f_param(0u), 0.005);
    let reach = max(f_param(1u), 0.002);
    let spread = clamp(f_param(2u), 0.0, 1.0);
    let split = clamp(f_param(3u), 0.0, 1.0);
    let idle = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.125);
    let cracks = max(f_param(6u), 0.0);
    let detail = clamp(f_param(7u), 0.0, 1.0);
    let burst = max(f_param(8u), 0.0);
    let drive = max(f_param(9u), 0.0);
    let gain = f_param(11u);
    let sm_mode = u32(f_param(13u) + 0.5);
    let sm_amt = clamp(f_param(14u), 0.0, 1.0);

    let res = state.resolution.xy;
    let aspect = res.x / max(res.y, 1.0);
    let bps = max(state.bpm, 1.0) / 60.0;
    let beats = state.time * bps;

    // Shards: Voronoi cells in square units; F1, F2 and the nearest cell's id.
    let p = vec2<f32>(uv.x * aspect, uv.y) / shard;
    let n = floor(p);
    let f = p - n;
    var f1 = 8.0; var f2 = 8.0;
    var cid = vec2<f32>(0.0);
    var cpos = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = h3(cell_u(n.x + g.x), cell_u(n.y + g.y), 3u).xy;
            let r = g + o - f;
            let d = dot(r, r);
            if (d < f1) { f2 = f1; f1 = d; cid = n + g; cpos = n + g + o; }
            else if (d < f2) { f2 = d; }
        }
    }
    let hc = h3(cell_u(cid.x), cell_u(cid.y), 7u);
    let centre_uv = vec2<f32>(cpos.x * shard / aspect, cpos.y * shard);

    // Shards only break near the outlines: the source map blurred to `reach` at the
    // shard's centre.
    let near = conditioning_field(u32(f_param(10u) + 0.5), centre_uv, reach);
    let loose_ok = smoothstep(0.01, 0.08, near);

    // When a shard flies: its own staggered beat (idle), plus every kick.
    let ph = beats * rate + hc.z * 7.0;
    let e = floor(ph);
    let he = h3(cell_u(cid.x), cell_u(cid.y), u32(max(e, 0.0)) % 65536u + 11u);
    let since = fract(ph) / (rate * bps);
    var amt = select(0.0, exp(-since * 5.0), he.x < idle * 0.5);
    let kick = min(state.onset_low * burst, 1.5) * (0.4 + 0.6 * hc.y);
    let hiss = min(state.audio_high * drive, 1.0) * 0.3;
    amt = loose_ok * max(max(amt, kick), hiss * he.y);

    let ang = he.y * 6.2832;
    let disp = vec2<f32>(cos(ang) / aspect, sin(ang)) * spread * 0.11 * amt;
    let k = 1.0 + 1.2 * split;
    let g = drawing(uv - disp, detail);
    let rr = drawing(uv - disp * k, detail);
    let bb = drawing(uv - disp / k, detail);

    // Cracks: the shard borders glow while the shard is loose.
    let edge = sqrt(f2) - sqrt(f1);
    let crack = (1.0 - smoothstep(0.0, 0.06, edge)) * amt * cracks;

    let ink = c_param(0u).rgb * c_param(0u).rgb;
    let ca = c_param(1u).rgb * c_param(1u).rgb;
    let cb = c_param(2u).rgb * c_param(2u).rgb;
    let lift = 0.75 + 0.9 * amt;
    // A loose shard's glass catches a little light (one in three).
    let glint = select(0.0, 0.16 * amt * amt, hc.x > 0.66);
    var col = (ink * g + ca * max(rr - g, 0.0) * 1.3 + cb * max(bb - g, 0.0) * 1.3) * lift + ink * (crack + glint);

    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { col *= mix(1.0, fm, sm_amt); }
        else { col *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    col = (vec3<f32>(1.0) - exp(-col * 1.5)) * mask * gain;
    col = max(col, vec3<f32>(0.0));
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
