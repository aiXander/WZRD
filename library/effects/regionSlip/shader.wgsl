// regionSlip — a clip effect: the clip cut into slices across each region's own box
// (rows, columns, or alternating per bar), and on every sequencer step a share of the
// slices slip sideways along themselves with an RGB split, a few drop out to black, and
// slipped slices get hard bright edges. Slips ease back over `decay`; ratchets at the end
// of every bar; kicks slip more slices. Untouched slices play the clip as it is.
//
// Dials (f_param): 0 slices, 1 orient, 2 density, 3 rate, 4 roll, 5 shift, 6 split,
// 7 gaps, 8 edges, 9 decay, 10 burst, 11 gain, 12–14 trio. Colours: 0 edge.

#import clip
#import color
#import hash
#import light
#import time

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let slices = max(f_param(0u), 1.0);
    let orient = u32(f_param(1u) + 0.5);
    let density = clamp(f_param(2u), 0.0, 1.0);
    let rate = f_param(3u);
    let roll = clamp(f_param(4u), 0.0, 1.0);
    let shift = clamp(f_param(5u), 0.0, 1.0);
    let split = clamp(f_param(6u), 0.0, 1.0);
    let gaps = clamp(f_param(7u), 0.0, 1.0);
    let edges = max(f_param(8u), 0.0);
    let decay = max(f_param(9u), 0.01);
    let burst = max(f_param(10u), 0.0);
    let gain = f_param(11u);
    let sm_mode = u32(f_param(13u) + 0.5);
    let sm_amt = clamp(f_param(14u), 0.0, 1.0);

    let res = state.resolution.xy;
    let clk = seq_clock(rate, roll);
    let epoch = u32(max(clk.x, 0.0)) % 65536u;
    let env = exp(-clk.y / decay);
    let bar = floor(state.time * max(state.bpm, 1.0) / 240.0);
    let bb = region_bbox();
    let size = max(bb.zw - bb.xy, vec2<f32>(1e-4));
    let local = (uv - bb.xy) / size;
    var o = orient;
    if (orient == 2u) { o = u32(bar) % 2u; }
    let across = select(local.y, local.x, o == 1u);
    let span_px = select(size.y * res.y, size.x * res.x, o == 1u);
    let sidx = floor(across * slices);
    let salt = u32(region_seed() * 65536.0);
    let hs = h3(cell_u(sidx), epoch, salt + 11u);
    let kick = min(state.onset_low * burst, 1.5);
    let slipped = hs.x < clamp(density + 0.3 * kick, 0.0, 0.95);

    if (!slipped) {
        var c0 = fx_in(uv).rgb;
        if (sm_amt > 0.0) {
            let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
            if (sm_mode == 0u) { c0 *= mix(1.0, fm, sm_amt); } else { c0 *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
        }
        return finish_clip(c0, mask, gain);
    }
    if (hs.z < gaps * env) { return vec4<f32>(0.0); }

    var dir = vec2<f32>(1.0, 0.0);
    if (o == 1u) { dir = vec2<f32>(0.0, 1.0); }
    let amt = (hs.y - 0.5) * shift * 0.35 * (0.25 + 0.75 * env) * (1.0 + 0.5 * kick);
    let d = dir * amt * vec2<f32>(res.y / res.x, 1.0) * select(1.0, res.x / res.y, o == 1u);
    let sp = dir * split * 0.012 * env * vec2<f32>(res.y / res.x, 1.0);
    let g = fx_in(clamp_box(uv - d)).rgb;
    let r = fx_in(clamp_box(uv - d + sp)).r;
    let b = fx_in(clamp_box(uv - d - sp)).b;
    var c = vec3<f32>(r, g.g, b);

    let f = fract(across * slices);
    let edge_px = min(f, 1.0 - f) * span_px / slices;
    let border = (1.0 - smoothstep(0.5, 2.0, edge_px)) * edges * env;
    let ec = c_param(0u).rgb * c_param(0u).rgb;
    c += ec * border * smoothstep(0.02, 0.2, lum(c));   // edges only where the clip has light
    if (sm_amt > 0.0) {
        let fm = conditioning_field(u32(f_param(12u) + 0.5), uv, 0.004);
        if (sm_mode == 0u) { c *= mix(1.0, fm, sm_amt); } else { c *= smoothstep(sm_amt - 0.1, sm_amt, fm); }
    }
    return finish_clip(c, mask, gain);
}
