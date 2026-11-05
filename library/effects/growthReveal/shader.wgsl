// growthReveal — the clip (or the stage under it) is revealed by growth: it lights up
// where the growth has arrived and clears again with it. Masks anything: as a layer's
// own effect over a clip, or as the last stage over another effect.
//
// `floor` is how much of the ungrown picture still shows (0 = black). The front's band
// mixes `front_color` with the picture's own colour.

// The one place this effect reads its input (the clip, or the upstream stage).
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// ───── growth timing: SHARED with growthBloom / growthReveal, keep the two copies identical ─────
// Growth maps (`growth_*` conditioning maps) hold each pixel's arrival time, white = first,
// 255 = first … 1 = last, 0 = never lit. Any graded map works as an order (white first).
// Dials 0..15 are the same in both effects (the "Growth" section).

const GR_TAU: f32 = 6.28318530718;

// Arrival 0 (first) … 1 (last), 2 = never lit. Blur 0: a blurred read mixes in the
// never-lit zeros at the domain's edge and makes it late.
fn gr_arrival(field: u32, uv: vec2<f32>) -> f32 {
    let r = conditioning_field(field, uv, 0.0);
    if (r < 0.5 / 255.0) { return 2.0; }
    return clamp((1.0 - r) * 255.0 / 254.0, 0.0, 1.0);
}

fn gr_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

// lit = clamp((lead − t) / soft) · clamp((t − trail) / soft) · fade
struct GrEdges {
    lead: f32,
    trail: f32,
    fade: f32,
    kind: u32,     // 0 a cycle / Manual; 1 Hit and 2 Audio: only a thin band glows bright
    env: f32,      // Hit's wave strength (1 → 0); 1 otherwise
};

// One loop of the cycle at phase p: fill, hold full, clear (Wipe / Shrink / Fade), hold empty.
fn gr_cycle(p: f32, clear: u32, hold: f32, soft: f32) -> GrEdges {
    let h = clamp(hold, 0.0, 0.4);
    let fill = (1.0 - 2.0 * h) * 0.5;
    let full = 1.0 + soft;
    let empty = -soft;
    var e = GrEdges(0.0, empty, 1.0, 0u, 1.0);
    if (p < fill) {
        e.lead = p / fill * full;
    } else if (p < fill + h) {
        e.lead = full;
    } else if (p < 2.0 * fill + h) {
        let u = (p - fill - h) / fill;
        e.lead = full;
        if (clear == 0u) { e.trail = empty + u * (1.0 + 2.0 * soft); }  // Wipe: same order
        else if (clear == 1u) { e.lead = (1.0 - u) * full; }             // Shrink: reverse
        else { e.fade = 1.0 - smoothstep(0.0, 1.0, u); }                 // Fade: whole wall
    }
    return e;
}

// The play modes (surfaceWarp's vocabulary minus Auto). Photosensitivity: a fill → clear
// cycle never runs faster than once a second, and a Fade-clear never under 0.33 s.
fn gr_edges(play: u32, speed: f32, ride: f32, band: u32, decay: f32, phase: f32,
            hold: f32, clear: u32, soft: f32) -> GrEdges {
    let bpm = max(state.bpm, 1.0);
    let bars = state.time * bpm / 240.0;
    let fill = (1.0 - 2.0 * clamp(hold, 0.0, 0.4)) * 0.5;
    var min_cycle = 1.0;                                   // seconds
    if (clear == 2u) { min_cycle = max(min_cycle, 0.33 / max(fill, 1e-3)); }
    let max_speed = 240.0 / bpm / min_cycle;               // cycles per bar
    var level = state.audio_low;
    var onset = state.onset_low;
    if (band == 1u) { level = state.audio_mid; onset = state.onset_mid; }
    if (band == 2u) { level = state.audio_high; onset = state.onset_high; }
    if (play == 0u) {                                      // Loop: the integrated phase
        var p = fract(ride);
        if (speed > max_speed) { p = fract(bars * max_speed); }
        return gr_cycle(p, clear, hold, soft);
    }
    if (play == 1u) {                                      // Beat: on the bar grid
        return gr_cycle(fract(bars * min(speed, max_speed)), clear, hold, soft);
    }
    if (play == 2u) {
        // Audio: louder = grown further. The level can pump on every kick, so only the
        // front glows bright and the grown part stays a faint fill (gr_light): no strobe.
        return GrEdges(clamp(level, 0.0, 1.0) * (1.0 + soft), -soft, 1.0, 2u, 1.0);
    }
    if (play == 3u) {
        // Hit: each onset sends a wave out from the seeds that crosses the whole order in
        // `decay` seconds at a constant pace. Seconds since the onset come back out of the
        // engine's envelope (exp(−s / τ), τ = 0.18 / 0.15 / 0.10 s for low / mid / high,
        // `compositor::mod.rs` FrameState). `env` here: the wave's strength, 1 → 0.
        var tau = 0.18;
        if (band == 1u) { tau = 0.15; }
        if (band == 2u) { tau = 0.10; }
        let travel = max(decay, 0.4);
        let secs = -tau * log(max(onset, 1e-6));
        var env = smoothstep(0.0, 0.08, secs) * (1.0 - smoothstep(0.8, 1.0, secs / travel));
        if (onset <= 0.0) { env = 0.0; }
        return GrEdges(clamp(secs / travel, 0.0, 1.0) * (1.0 + soft), -soft, 1.0, 1u, env);
    }
    return GrEdges(clamp(phase, 0.0, 1.0) * (1.0 + soft), -soft, 1.0, 0u, 1.0);  // Manual
}

// (body, front): how lit the pixel is behind the front, and the bright band at the edge.
fn gr_light(uv: vec2<f32>, t_in: f32) -> vec2<f32> {
    let direction = u32(f_param(1u) + 0.5);
    let play = u32(f_param(2u) + 0.5);
    let soft = max(f_param(9u), 1.0 / 255.0);              // below 1/255 the 8-bit field steps
    let e = gr_edges(play, f_param(3u), i_param(3u), u32(f_param(4u) + 0.5), f_param(5u),
                     f_param(6u), f_param(7u), u32(f_param(8u) + 0.5), soft);
    let front_w = max(f_param(10u), 1e-3);
    let inner = u32(f_param(12u) + 0.5);
    let trail_len = max(f_param(13u), 0.01);
    let fizz = f_param(15u);
    if (t_in > 1.5) { return vec2<f32>(0.0); }             // never lit
    var t = t_in;
    if (direction == 1u) { t = 1.0 - t; }                  // In: from the last places back
    if (fizz > 0.0) {
        let px = floor(uv * state.resolution.xy);
        t += (gr_hash(px + floor(state.time * 12.0)) - 0.5) * fizz * 0.06;
    }
    let lit = clamp((e.lead - t) / soft, 0.0, 1.0) * clamp((t - e.trail) / soft, 0.0, 1.0) * e.fade;
    let behind = max(e.lead - t, 0.0);
    // The band at the growing edge (and at a Wipe's clearing edge), only while it moves.
    var front = exp(-pow(behind / front_w, 2.0)) * step(t, e.lead + soft)
        * (1.0 - smoothstep(1.0 - 0.05, 1.0 + soft, e.lead)) * step(1e-4, e.lead);
    if (e.trail > -soft * 0.5 && e.trail < 1.0) {
        front = max(front, exp(-pow(max(t - e.trail, 0.0) / front_w, 2.0)) * step(e.trail - soft, t));
    }
    front *= e.fade;
    var body = lit;
    if (e.kind != 0u) {
        // Photosensitivity: each onset drops the previous band and a pumping level throws
        // it around, so the bright part stays under a tenth of the wall (check_flash's
        // area): trail and front capped at 3 % of the order. Audio keeps a faint fill.
        let tl = min(trail_len, 0.03);
        body = lit * exp(-behind / tl) * (1.0 - smoothstep(tl, 2.5 * tl, behind)) * e.env;
        let fw = min(front_w, 0.03);
        front = exp(-pow(behind / fw, 2.0)) * step(t, e.lead + soft) * step(behind, 2.5 * fw) * e.env;
        if (e.kind == 2u) { body = max(body, lit * 0.1); }
    } else if (inner == 1u) {                              // Trail: only a travelling wave
        body = lit * exp(-behind / trail_len);
    } else if (inner == 2u) {                              // Ripples: geodesic rings
        let waves = max(f_param(14u), 1.0);
        let bars = state.time * max(state.bpm, 1.0) / 240.0;
        let r = fract(t * waves - bars);
        body = lit * (0.12 + 0.88 * pow(1.0 - r, 4.0));
    }
    return vec2<f32>(body, front);
}

// The surface-map trio's Mask / Reveal / Delay. Delay pushes the arrival later where the
// map is dark, so the growth waits for it. Continuous at amount 0.
fn gr_delay(t: f32, map: u32, uv: vec2<f32>, amount: f32) -> f32 {
    if (t > 1.5) { return t; }
    let f = conditioning_field(map, uv, 0.0);
    return (t + amount * (1.0 - f)) / (1.0 + amount);
}

fn gr_gate(mode: u32, map: u32, uv: vec2<f32>, amount: f32) -> f32 {
    if (mode == 2u) { return 1.0; }
    let f = conditioning_field(map, uv, 0.0);
    if (mode == 0u) { return mix(1.0, f, amount); }
    return smoothstep(amount - 0.1, amount, f);
}
// ───── end of the shared growth timing ─────

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let field = u32(f_param(0u) + 0.5);
    let floor_v = clamp(f_param(16u), 0.0, 1.0);
    let gain = f_param(17u);
    let map = u32(f_param(18u) + 0.5);
    let map_mode = u32(f_param(19u) + 0.5);
    let map_amount = clamp(f_param(20u), 0.0, 1.0);
    let front_gain = f_param(11u);

    var t = gr_arrival(field, uv);
    if (map_amount > 0.0 && map_mode == 2u) { t = gr_delay(t, map, uv, map_amount); }
    let l = gr_light(uv, t);
    let show = floor_v + (1.0 - floor_v) * l.x;
    if (show <= 0.0 && l.y <= 0.0) { return vec4<f32>(0.0); }

    let src = fx_in(uv);
    var o = src * show;
    if (l.y > 0.0) {
        let own = src.rgb / max(src.a, 1e-4);
        let fcol = c_param(0u).rgb * c_param(0u).rgb;
        // Scaled by the picture's own brightness, so black stays black.
        let band = mix(own, fcol * max(own.r, max(own.g, own.b)), 0.5) * (l.y * front_gain);
        o = vec4<f32>(o.rgb + band, max(o.a, max(band.r, max(band.g, band.b))));
    }
    if (map_amount > 0.0) { o *= gr_gate(map_mode, map, uv, map_amount); }
    return o * (mask * gain);
}
