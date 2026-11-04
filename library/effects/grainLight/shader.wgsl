// grainLight — light that crawls along the wall's own grain. Library generator.
// Audio: `kick`.
//
// The first effect written on the engine's surface reads (shader-memory plan S1):
// it never looks at a clip. `surface_flow` gives the direction the wall's lines run
// (mortar courses, carvings, planks, cracks) and how sure that direction is; light
// travels along it in thin streaks, so the wall's own drawing carries the light.
// Three gates keep it on the stone: the lines themselves (edge strength near the
// pixel, sharpened by `follow`), coherence (blank plaster and noise have no
// direction, so they stay dark) and `surface_albedo` (sky, glass and dark slate
// return nothing, so nothing is sent there; `wall` blends that gate in).
//
// A line field has no sign (a mortar course runs left as much as right), so the
// direction is turned to run up / right; lines at about 22° below the horizontal
// are where that choice flips, and the streaks there change heading.
//
// `speed` is integrated in bars (descriptor `"integrate": {"clock": "bars"}`): riding
// it never jumps the streaks. Surface (f_param 8–10, the map trio): Mask / Reveal
// light by the picked map; Trace swaps the photo's own line gate for the map's lines
// (outlines, line art, depth contours), so the streaks crawl along those instead;
// Delay shifts each streak's timing by the map, so the crawl arrives at the map's
// white later than at its dark and a wave of light travels across it.

const TAU: f32 = 6.2831853;

fn hash1(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 311.7) * 43758.5453);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// ── The surface-map trio: f_param 8 map (catalog index), 9 mode, 10 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_TRACE: u32 = 2u;
const M_DELAY: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(8u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let scale = max(f_param(0u), 0.05);
    let speed = f_param(1u);
    let tail = max(f_param(2u), 0.02);
    let grain = max(f_param(3u), 0.0);
    let follow = f_param(4u);
    let wall = f_param(5u);
    let kick = f_param(6u);
    let gain = f_param(7u);
    let tint = c_param(0u).rgb;
    let sm_mode = u32(f_param(9u) + 0.5);
    let sm_amt = clamp(f_param(10u), 0.0, 1.0);
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }

    // Which way the grain runs (broad), and how much line there is right here (fine).
    let px = 1.0 / max(state.resolution.y, 1.0);
    let flow = surface_flow(uv, grain);
    let fine = surface_flow(uv, 1.5 * px);
    let around = surface_flow(uv, 0.01).w;
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var d = flow.xy * vec2<f32>(aspect, 1.0); // a unit vector in canvas-height space
    if (dot(d, vec2<f32>(0.38, -0.92)) < 0.0) {
        d = -d;
    }
    let side = vec2<f32>(-d.y, d.x);
    let p = uv * vec2<f32>(aspect, 1.0);
    let along = dot(p, d);
    let across = dot(p, side);

    // Lanes across the grain, each with its own pace and spacing, wide enough that
    // a mortar course sits in one. In each, streaks with a soft white head and a
    // tail fading behind it. The lines themselves (below) say where across the
    // grain the light is, so the lanes only set its timing.
    let lanes = 18.0 * scale;
    let lane = floor(across * lanes);
    let h = hash1(lane * 1.618 + 0.5);
    let h2 = hash1(lane * 7.31 + 2.0);
    // `speed` is travel in quarter canvas heights per bar; streaks every 0.05–0.15.
    // ∫ speed d(bars) (descriptor `integrate`, clock bars).
    let travel = i_param(1u);
    let spacing = (0.05 + 0.1 * h) / scale;
    var x = (along - travel * 0.25 * mix(0.6, 1.4, h2)) / spacing + h * 7.0;
    // The map: one read in every mode, none at amount 0.
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        sm_f = sm_field(uv, select(1.5 * px, 0.02, sm_mode == M_DELAY));
        if (sm_mode == M_DELAY) {
            x -= sm_f * 3.0 * sm_amt;
        }
    }
    let f = fract(x);
    let streak = exp(-(1.0 - f) / tail) * (1.0 - smoothstep(0.97, 1.0, f));

    // The gates: on a line, with a direction, where the wall returns light.
    // A line is more edge here than around it: mortar, a carved rim, a crack — not
    // the texture of rough stone, which is edge everywhere.
    var line = smoothstep(0.0, mix(0.05, 0.25, follow), fine.w - around) * smoothstep(0.05, 0.3, fine.w);
    if (sm_amt > 0.0 && sm_mode == M_TRACE) {
        line = mix(line, smoothstep(0.1, 0.6, sm_f), sm_amt);
    }
    let sure = smoothstep(0.15, 0.6, flow.z);
    let alb = luma(surface_albedo(uv, 0.004));
    let reads = mix(1.0, smoothstep(0.1, 0.7, alb), wall);

    // A kick lights every line for a moment, gently: a lying-down audience.
    let surge = kick * state.onset_low * 0.35;
    var i = clamp((streak * sure + surge) * line * reads * gain, 0.0, 1.0);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            i *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            i *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    let head = smoothstep(0.85, 0.98, f) * streak;
    let col = mix(tint, vec3<f32>(1.0), head * 0.6);
    return vec4<f32>(col * i, i) * mask;
}
