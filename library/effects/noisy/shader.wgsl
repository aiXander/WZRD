// noisy — animated static mixed into the clip (Resolume's Noisy).
// Library clip effect. Audio: drive `amount`.
//
// One clip tap and one integer hash per pixel. Each `size`-pixel grain draws a random
// value that re-rolls `rate` times a second (0 = frozen grain). The static is scaled by
// the clip's own brightness (its brightest channel), so it sits only where the clip is
// lit and black stays exactly black. The noise averages 1, so `amount` changes the
// texture, not the overall brightness.
//
// `rate` only seeds a hash, so it is read as plain time × rate: a ride re-rolls the
// grain, which is what it does anyway.
//
// Surface (`map`, `map_mode`, `map_amount`): Mask / Reveal gate the light by the wall's
// map; Amount scales the static by the map (none on its black), so only the wall's
// lines or pale stone crackle.

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    let c = fx_in(uv);
    let env = max(c.r, max(c.g, c.b));
    if (env <= 0.0) {
        return vec4<f32>(0.0);
    }
    var amount = clamp(f_param(0u), 0.0, 1.0);
    var light = mask * f_param(4u);
    let map_amt = clamp(f_param(7u), 0.0, 1.0);
    if (map_amt > 0.0) {
        let mode = u32(f_param(6u) + 0.5);
        let field = conditioning_field(u32(f_param(5u) + 0.5), uv, 0.0);
        if (mode == 0u) {
            light *= mix(1.0, field, map_amt);
        } else if (mode == 1u) {
            light *= smoothstep(map_amt - 0.1, map_amt, field);
        } else {
            amount *= mix(1.0, field, map_amt);
        }
    }
    let cell = vec2<u32>(uv * state.resolution.xy / max(f_param(1u), 1.0));
    // The frame counter wraps every 4096 re-rolls, long before time loses precision.
    let frame = u32(floor(state.time * f_param(2u)) % 4096.0);
    let n = vec3<f32>(pcg3d(vec3<u32>(cell, frame))) * 4.6566129e-10;   // 0..2, mean 1
    let tint = u32(f_param(3u) + 0.5);
    var grain = c.rgb * n.x;
    if (tint == 1u) {
        grain = vec3<f32>(env * n.x);
    } else if (tint == 2u) {
        grain = env * n;
    }
    return vec4<f32>(mix(c.rgb, grain, amount), c.a) * light;
}
