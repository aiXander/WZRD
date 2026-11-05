// What an audience sees: projector light on the real wall. THE ONE DEFINITION of
// this physics: the Design room's preview, `render-core --still` and
// `render-core --simulate` (so the `simulate_projection` tool) all compile this
// file. Change the model here and every one of them changes.
// Map, dials and traps: docs/reference/wall-model.md.
//
// In linear light, per channel, at `amount` 1:
//
//   sent      = the projector's light (`wall_sent`)
//   reflected = albedo × sent × projector
//   seen      = roll_off((albedo × leak × projector + reflected + room) × exposure)
//
//   albedo  the wall's reflectance photo, divided by the wall's luminance under the
//           regions, so a typical lit patch sends light back 1:1 (exposure adapted
//           to the projection); cracks swallow light, pale stone throws it back, a
//           tinted wall tints it. Always the bright crop when there is one: the
//           darkened photo is histogram-processed, not a measurement.
//   room    the wall under room light. It adds light; it never changes how the
//           projection reflects.
//   amount  blends from the ideal black screen (0: exactly what the projector is
//           sent) to the full model (1), and scales the room with it.
//
// `sent` clips first: a projector can't emit a composite's overdrive, so that never
// reaches the wall. The total then rolls off instead of clipping per channel, which
// would turn saturated light pale on bright patches.
//
// Keep it closed-form and per-pixel, monotonic in `sent`: `wall_compensate` solves it
// backwards for the signal that lands closest to a target.

const WALL_SHOULDER: f32 = 0.3; // the top of the range the roll-off claims at amount 1

// `wall_model::WallDials`: the numbers a show calibrates.
struct WallDials {
    // rgb = projector_white × projector_gain, a = exposure
    projector: vec4<f32>,
    // (black_level, albedo_max, reflectance_contrast, projector_gamma; 0 = the sRGB curve)
    levels: vec4<f32>,
};

// The light reaching the wall, from the composite's linear light.
fn wall_sent(light: vec3<f32>, amount: f32, dials: WallDials) -> vec3<f32> {
    let clipped = min(light, vec3<f32>(1.0));
    let gamma = dials.levels.w;
    if (gamma <= 0.0) {
        return clipped;
    }
    // A projector with its own curve: back to the signal, through that curve.
    let c = max(clipped, vec3<f32>(0.0));
    let signal = select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
    return mix(clipped, pow(signal, vec3<f32>(gamma)), amount);
}

// The patch's albedo: its reflectance over the wall's luminance, so a typical lit
// patch is 1, spread by `reflectance_contrast` and capped at `albedo_max`. Effects
// read it as `surface_albedo` (the effect prelude composes this file in).
// The contrast is an exponent on the patch's luminance only, so the hue holds: on
// the first real wall (fey) the photo had each material's colour right and only
// understated how dark the dark ones are. A per-channel exponent over-saturated them.
fn wall_albedo(reflectance: vec3<f32>, wall_luma: f32, dials: WallDials) -> vec3<f32> {
    var ratio = max(reflectance / wall_luma, vec3<f32>(0.0));
    if (dials.levels.z != 1.0) {
        let luma = max(dot(ratio, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        ratio = ratio * pow(luma, dials.levels.z - 1.0);
    }
    return clamp(ratio, vec3<f32>(0.0), vec3<f32>(dials.levels.y));
}

// How much of the projector's light each channel of this patch returns.
fn wall_transfer(reflectance: vec3<f32>, amount: f32, wall_luma: f32, dials: WallDials) -> vec3<f32> {
    return mix(vec3<f32>(1.0), wall_albedo(reflectance, wall_luma, dials) * dials.projector.rgb, amount);
}

fn wall_seen(sent: vec3<f32>, room_photo: vec3<f32>, reflectance: vec3<f32>, amount: f32, wall_luma: f32, room_gain: f32, dials: WallDials) -> vec3<f32> {
    let leak = vec3<f32>(dials.levels.x * amount);
    let reflected = (sent + leak) * wall_transfer(reflectance, amount, wall_luma, dials);
    let room = room_photo * (room_gain * amount);
    let exposure = mix(1.0, dials.projector.a, amount);
    return wall_shoulder((reflected + room) * exposure, amount);
}

// The inverse, v1 (the Wall correction master): what to send so the wall shows this
// light as a perfect neutral wall would, `light / albedo^strength` per channel.
// Aiming at the neutral wall (what the report's `delta_e` measures against), the
// room, gain and exposure cancel: black stays black. `reflectance` is the blurred
// copy (`wall_model::correction_photo`), so it corrects materials, not cracks.
// Where the wall returns ~nothing (glass, sky, a `region_gain` of 0) the light goes
// out as sent, easing in over WALL_FLOOR..2×WALL_FLOOR. A pixel pushed past 1 scales
// all three channels down together: the hue holds, brightness gives. Skips the
// projector curve and the roll-off (v1; docs/TODO/wall-compensation.md).
const WALL_FLOOR: f32 = 0.05;

fn wall_compensate(light: vec3<f32>, reflectance: vec3<f32>, strength: f32, wall_luma: f32, dials: WallDials) -> vec3<f32> {
    let albedo = wall_albedo(reflectance, wall_luma, dials);
    let reach = smoothstep(WALL_FLOOR, 2.0 * WALL_FLOOR, max(albedo.r, max(albedo.g, albedo.b)));
    let gain = mix(vec3<f32>(1.0), pow(max(albedo, vec3<f32>(WALL_FLOOR)), vec3<f32>(-strength)), reach);
    let out = light * gain;
    let peak = max(out.r, max(out.g, out.b));
    return out / max(peak, 1.0);
}

// Identity below the knee; above it the brightest channel eases toward 1 and the
// other two scale with it, which keeps the hue. Callers guarantee amount > 0.
fn wall_shoulder(c: vec3<f32>, amount: f32) -> vec3<f32> {
    let peak = max(c.r, max(c.g, c.b));
    let span = WALL_SHOULDER * amount;
    let knee = 1.0 - span;
    if (peak <= knee) {
        return c;
    }
    return c * (knee + span * (1.0 - exp((knee - peak) / span))) / peak;
}
