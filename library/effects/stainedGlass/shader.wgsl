// stainedGlass — flat panes in lead.
// Library footage effect. Audio: drive `lead`.
//
// Voronoi by true edge distance (two 3×3 passes). Each pane reads the clip round
// its seed once, so everything inside a pane is one colour and clip noise only
// breathes the pane. Lead is plain absence of light.
// Surface (`map`, `map_mode`, `map_amount`): one map read per pane, at its
// seed, only while the fader is up, so whole panes answer the wall: Mask dims
// them, Reveal puts the panes on the map's dark parts out first, Tint turns
// each pane's hue by the map (on regions_color every region its own glass).

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
// Neighbour reads clamp into the box, or its edge pulls in a dark seam.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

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

const TAU: f32 = 6.2831853;

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let cells = max(f_param(0u), 1.0);
    let jitter = clamp(f_param(1u), 0.0, 1.0);
    let lead = f_param(2u);
    let glow = clamp(f_param(3u), 0.0, 1.0);
    let saturation = f_param(4u);
    let drift = f_param(5u);
    let gain = f_param(6u);
    let map_mode = round(f_param(8u));
    let amount = clamp(f_param(9u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let to_cell = cells / res.y;
    let x = uv * res * to_cell;
    let n = floor(x);
    let f = x - n;
    // `drift` is integrated (radians so far, wrapped at 100 turns): riding it never jumps.
    let t = i_param(5u);

    var m = vec2<f32>(0.0);
    var seed = vec2<f32>(0.0);
    var f1 = 8.0;
    for (var j = -1; j <= 1; j = j + 1) { for (var i = -1; i <= 1; i = i + 1) {
        let g = vec2<f32>(f32(i), f32(j));
        let h = hash22(n + g + vec2<f32>(4096.0));
        let o = vec2<f32>(0.5) + jitter * 0.5 * sin(t + TAU * h);
        let rv = g + o - f;
        let d = dot(rv, rv);
        if (d < f1) { f1 = d; m = rv; seed = n + g + o; }
    } }
    var edge = 8.0;
    for (var j = -1; j <= 1; j = j + 1) { for (var i = -1; i <= 1; i = i + 1) {
        let g = vec2<f32>(f32(i), f32(j));
        let h = hash22(n + g + vec2<f32>(4096.0));
        let o = vec2<f32>(0.5) + jitter * 0.5 * sin(t + TAU * h);
        let rv = g + o - f;
        if (dot(m - rv, m - rv) > 1e-5) { edge = min(edge, dot(0.5 * (m + rv), normalize(rv - m))); }
    } }

    let seed_uv = seed / to_cell / res;
    let d = 0.2 / to_cell / res;
    let rgb = (tap(seed_uv).rgb * 2.0 + tap(seed_uv + d).rgb + tap(seed_uv - d).rgb
             + tap(seed_uv + vec2<f32>(d.x, -d.y)).rgb + tap(seed_uv + vec2<f32>(-d.x, d.y)).rgb) / 6.0;
    let grey = vec3<f32>(dot(rgb, LUMA));
    var col = max(mix(grey, rgb, saturation), vec3<f32>(0.0));
    col *= mix(1.0, smoothstep(0.75, 0.0, sqrt(f1)) * 1.5 + 0.1, glow);

    let edge_px = edge / to_cell;
    col *= smoothstep(lead * 0.5 - 0.7, lead * 0.5 + 0.7, edge_px);
    if (amount > 0.0) {
        // Surface: one read at the pane's seed, a quarter pane wide.
        let f = conditioning_field(u32(f_param(7u)), clamp(seed_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.25 / cells);
        if (map_mode < 1.5) {
            col *= select(mix(1.0, f, amount), smoothstep(amount - 0.1, amount, f), map_mode > 0.5);
        } else {
            // Tint: turn the pane's colour about the grey axis, up to a full turn
            let a = amount * f * TAU;
            let k = vec3<f32>(0.57735027);
            col = max(col * cos(a) + cross(k, col) * sin(a) + k * dot(k, col) * (1.0 - cos(a)), vec3<f32>(0.0));
        }
        return vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
    }
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * (mask * gain);
}
