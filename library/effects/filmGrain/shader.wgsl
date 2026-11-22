// filmGrain: the film grain of thermalHalo / bodyHeat / satinDrape as a clip effect. Single
// grains plus soft clumps two and five grains wide, re-rolled `rate` times a second, so it
// reads as film stock and not as white noise (that is `noisy`). The grain multiplies the
// clip's own light: black stays exactly black, it is strongest in the mid light and
// thins in the brightest parts, and it averages out, so the clip keeps its brightness.
//
// Floats: 0 amount, 1 size (px), 2 rate (Hz), 3 gain, 4-6 the surface-map trio (hidden in
// the app: this effect shows four dials).

#import clip
#import noise

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let c = fx_in(uv);
    let lum = max(c.r, max(c.g, c.b));
    if (lum <= 0.0) { return vec4<f32>(0.0); }
    let amount = f_param(0u);
    let size = max(f_param(1u), 0.5);
    // The frame counter wraps every 512 re-rolls, long before time loses precision.
    let fr = floor(state.time * f_param(2u)) % 512.0;
    let px = uv * state.resolution.xy / size;
    let o = vec2<f32>(fr * 37.0, fr * 91.0);
    let n1 = hash22(floor(px) + o).x;
    let n2 = vnoise(px / 2.3 + o * 1.7);
    let n3 = vnoise(px / 5.5 + o * 0.9 + vec2<f32>(31.0, 7.0));
    let n = (0.38 * n1 + 0.4 * n2 + 0.22 * n3 - 0.5) * 1.6;
    var col = c.rgb * (1.0 + amount * 1.6 * (1.0 - 0.55 * min(lum, 1.0)) * n);
    let map_amt = f_param(6u);
    if (map_amt > 0.0) {
        let fld = conditioning_field(u32(f_param(4u) + 0.5), uv, 0.004);
        if (u32(f_param(5u) + 0.5) == 0u) { col *= mix(1.0, fld, map_amt); }
        else { col *= smoothstep(map_amt - 0.1, map_amt, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * f_param(3u);
    return vec4<f32>(col, clamp(max(c.a, max(col.r, max(col.g, col.b))), 0.0, 1.0));
}
