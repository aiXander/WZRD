// streak — brightness drags along one direction.
// Library footage effect. Audio: drive `length`.
//
// Walks 12 taps upstream with a slope toward the near end and keeps the
// brightest (above `threshold`, faded by distance). Each 2-px row across the
// direction has its own length from a fixed hash, which makes the fibres. Rows
// don't move, so it doesn't shimmer; only the image passing under them does.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the
// wall's map; Length scales the streaks by the map (× 0 on black … × 3 on
// white), so the picture smears along the wall's lines or pale stone and stays
// sharp elsewhere.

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

// The streaked clip at `uv`, the length × `k`, times `mask` × `g`.
fn streaked(uv: vec2<f32>, k: f32, mask: f32, g: f32) -> vec4<f32> {
    let length_px = f_param(0u) * k;
    let angle = f_param(1u) * TAU;
    let threshold = f_param(2u);
    let fibre = clamp(f_param(3u), 0.0, 1.0);
    let keep = clamp(f_param(4u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let dir = vec2<f32>(cos(angle), sin(angle));
    let row = floor(dot(uv * res, vec2<f32>(-dir.y, dir.x)) / 2.0 + 16384.0);
    let n = hash22(vec2<f32>(row, 7.0));
    let reach = length_px * mix(1.0, n.x * n.x, fibre);

    let c = fx_in(uv);
    var best = c.rgb * 0.0;
    var best_w = 0.0;
    for (var i = 1; i <= 12; i = i + 1) {
        let k = f32(i) / 12.0;
        let t = tap(uv - dir * reach * k * k / res);
        let l = sqrt(max(dot(t.rgb, LUMA), 0.0));
        let fall = 1.0 - k;
        let w = max(l - threshold, 0.0) * fall;
        if (w > best_w) {
            best_w = w;
            best = t.rgb * fall;
        }
    }
    let l0 = sqrt(max(dot(c.rgb, LUMA), 0.0));
    let own = c.rgb * max(keep, smoothstep(threshold, threshold + 0.1, l0));
    let col = max(own, best);
    return vec4<f32>(col, max(max(col.r, max(col.g, col.b)), c.a * keep)) * (mask * g);
}

fn map_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(6u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let gain = f_param(5u);
    let map_mode = round(f_param(7u));
    let map_amt = clamp(f_param(8u), 0.0, 1.0);
    if (map_amt > 0.0) {
        if (map_mode < 0.5) {
            return streaked(uv, 1.0, mask, gain * mix(1.0, map_field(uv, 0.0), map_amt));
        }
        if (map_mode < 1.5) {
            return streaked(uv, 1.0, mask, gain * smoothstep(map_amt - 0.1, map_amt, map_field(uv, 0.0)));
        }
        // Length: read a little soft, so a line's streaks don't stop dead at its edge.
        return streaked(uv, mix(1.0, 3.0 * map_field(uv, 0.006), map_amt), mask, gain);
    }
    return streaked(uv, 1.0, mask, gain);
}
