// lampReveal: shadowLamp's travelling lamp, lighting the picture instead of a bare wall.
// The picture playing through this effect (a clip, a generator) shows only where the
// lamp's light falls: a pool that moves with the lamp, cut by the hard shadows of what
// stands off the wall (a march through the depth map toward the lamp) and shaped by how
// each surface faces it. A twin lamp on the far side of the path lights it in a second
// tint. The lamp code is the same as shadowLamp's: change both together.
//
// Floats: 0 speed (orbits/min, integrated), 1 position, 2 path, 3 reach, 4 height,
// 5 relief, 6 soft, 7 pool, 8 twin, 9 bulb, 10 ambient, 11 react, 12 gain,
// 13-15 the surface-map trio. Colours: 0 lamp, 1 twin.

#import light
#import maps

const TAU: f32 = 6.2831853;
const STEPS: i32 = 14;

// Lamp position in square units: x 0..a, y up 0..1, z off the wall.
fn lamp_at(phase: f32, path: u32, reach: f32, height: f32, a: f32) -> vec3<f32> {
    let w = phase * TAU;
    var xy = vec2<f32>(0.0);
    if (path == 0u) {            // Orbit: circles the middle of the wall
        xy = vec2<f32>(a * 0.5 + cos(w) * reach * a * 0.5, 0.5 + sin(w) * reach * 0.5);
    } else if (path == 1u) {     // Sweep: left to right and back along a shallow arc
        let s = cos(w);
        xy = vec2<f32>(a * 0.5 + s * reach * a * 0.62, 0.6 + 0.2 * (1.0 - s * s));
    } else {                     // Sun: rises left, arcs over, sets right, passes under the floor
        xy = vec2<f32>(a * 0.5 - cos(w) * reach * a * 0.6, 0.05 + sin(w) * reach * 0.95);
    }
    return vec3<f32>(xy, height);
}

fn lamp_light(p: vec3<f32>, n: vec3<f32>, lamp: vec3<f32>, a: f32, relief: f32, soft: f32, pool: f32, jit: f32) -> f32 {
    let to = lamp - p;
    let dist = max(length(to), 1e-4);
    let l = to / dist;
    let ndl = dot(n, l);
    if (ndl <= 0.0) { return 0.0; }
    let f1 = 1.0 / (1.0 + dot(to.xy, to.xy) / (pool * pool));
    let fall = f1 * f1;

    // Only the part of the ray below the tallest relief can be blocked.
    var t_end = 1.0;
    if (lamp.z > relief) { t_end = clamp((relief - p.z) / max(lamp.z - p.z, 1e-4), 0.0, 1.0); }
    let rise = max(l.z, 0.03);           // the ray's own climb per unit travelled
    var shade = 1.0;
    for (var i = 0; i < STEPS; i++) {
        let t = t_end * (f32(i) + jit) / f32(STEPS);
        let q = p + to * t;
        let quv = vec2<f32>(q.x / a, 1.0 - q.y);
        if (quv.x < 0.0 || quv.x > 1.0 || quv.y < 0.0 || quv.y > 1.0) { break; }
        let h = surface_depth(quv, 0.0) * relief;
        // -1 = the ray clears a flat wall, 0 = it grazes the relief, > 0 = inside it.
        let x = ((h - q.z) / max(t * dist, 0.004)) / rise;
        shade = min(shade, 1.0 - smoothstep(-soft, soft * 0.25 + 0.02, x));
        if (shade < 0.004) { break; }
    }
    return ndl * fall * shade;
}

// The lamp itself: a small hot core with a halo, hidden while it passes behind
// something that stands further off the wall than it hangs.
fn bulb_glow(p: vec3<f32>, lamp: vec3<f32>, a: f32, relief: f32) -> f32 {
    let d = length(p.xy - lamp.xy);
    let g = exp(-d * d / 0.00012) + 0.22 * exp(-d / 0.035);
    if (g < 0.002) { return 0.0; }
    let luv = vec2<f32>(lamp.x / a, 1.0 - lamp.y);
    let front = surface_depth(clamp(luv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * relief;
    return g * smoothstep(-0.01, 0.01, lamp.z - front);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let position = f_param(1u);
    let path = u32(f_param(2u) + 0.5);
    let reach = f_param(3u);
    let height = max(f_param(4u), 0.01);
    let relief = max(f_param(5u), 0.001);
    let soft = clamp(f_param(6u), 0.02, 0.95);
    let pool = max(f_param(7u), 0.02);
    let twin = f_param(8u);
    let bulb = f_param(9u);
    let ambient = f_param(10u);
    let react = f_param(11u);
    let gain = f_param(12u);

    let a = state.resolution.x / state.resolution.y;
    let phase = i_param(0u) / 60.0 + position;
    let depth = surface_depth(uv, 0.0);
    var n = surface_normal(uv, 0.004);
    n = normalize(vec3<f32>(n.xy * (1.0 + 10.0 * relief), n.z));
    let p = vec3<f32>(uv.x * a, 1.0 - uv.y, depth * relief);
    // Re-rolled every frame: the eye averages the march's grain into a smooth penumbra.
    let frame = floor(state.time * 60.0) % 64.0;
    let jit = blue_noise(uv * state.resolution.xy + vec2<f32>(frame * 17.0, frame * 29.0)).x;

    let ca = c_param(0u).rgb;
    let cb = c_param(1u).rgb;
    let lamp_a = lamp_at(phase, path, reach, height, a);
    let swell_a = 1.0 + react * (0.2 * state.audio_low + 0.4 * state.onset_low);
    // What the lamps give this spot, and the lamps themselves as hot points.
    var light = ca * ca * swell_a * lamp_light(p, n, lamp_a, a, relief, soft, pool, jit);
    var bulbs = ca * ca * swell_a * bulb_glow(p, lamp_a, a, relief);
    if (twin > 0.0) {
        let lamp_b = lamp_at(phase + 0.5, path, reach, height, a);
        let swell_b = 1.0 + react * (0.2 * state.audio_high + 0.4 * state.onset_mid);
        light += cb * cb * twin * swell_b * lamp_light(p, n, lamp_b, a, relief, soft, pool, 1.0 - jit);
        bulbs += cb * cb * twin * swell_b * bulb_glow(p, lamp_b, a, relief);
    }
    var col = sample_image(uv).rgb * (vec3<f32>(ambient) + light * 3.0) + bulbs * bulb * 1.5;
    col = surface_trio(col, uv, 13u);
    return finish_clip(col, mask, gain);
}
