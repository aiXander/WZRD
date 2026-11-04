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
// Keep it closed-form and per-pixel, monotonic in `sent`: compensation will solve it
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
fn wall_albedo(reflectance: vec3<f32>, wall_luma: f32, dials: WallDials) -> vec3<f32> {
    var ratio = reflectance / wall_luma;
    if (dials.levels.z != 1.0) {
        ratio = pow(max(ratio, vec3<f32>(0.0)), vec3<f32>(dials.levels.z));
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
