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

const TAU: f32 = 6.2831853;

fn hash1(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 311.7) * 43758.5453);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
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
    let bars = state.time * state.bpm / 240.0;
    // `speed` is travel in quarter canvas heights per bar; streaks every 0.05–0.15.
    let spacing = (0.05 + 0.1 * h) / scale;
    let x = (along - bars * speed * 0.25 * mix(0.6, 1.4, h2)) / spacing + h * 7.0;
    let f = fract(x);
    let streak = exp(-(1.0 - f) / tail) * (1.0 - smoothstep(0.97, 1.0, f));

    // The gates: on a line, with a direction, where the wall returns light.
    // A line is more edge here than around it: mortar, a carved rim, a crack — not
    // the texture of rough stone, which is edge everywhere.
    let line = smoothstep(0.0, mix(0.05, 0.25, follow), fine.w - around) * smoothstep(0.05, 0.3, fine.w);
    let sure = smoothstep(0.15, 0.6, flow.z);
    let alb = luma(surface_albedo(uv, 0.004));
    let reads = mix(1.0, smoothstep(0.1, 0.7, alb), wall);

    // A kick lights every line for a moment, gently: a lying-down audience.
    let surge = kick * state.onset_low * 0.35;
    let i = clamp((streak * sure + surge) * line * reads * gain, 0.0, 1.0);
    let head = smoothstep(0.85, 0.98, f) * streak;
    let col = mix(tint, vec3<f32>(1.0), head * 0.6);
    return vec4<f32>(col * i, i) * mask;
}
