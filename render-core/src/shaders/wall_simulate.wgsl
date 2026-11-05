// `render-core --simulate`: the wall model over one frame of projector light, one
// output per pass. Prepended with `fullscreen_vs.wgsl` and `wall_model.wgsl`.

struct Simulate {
    dials: WallDials,
    // (the wall's luminance under the regions, the room photo's gain, which output, _)
    wall: vec4<f32>,
    // (the Wall correction master 0..1, _, _, _)
    correct: vec4<f32>,
};

@group(0) @binding(0) var light_tex: texture_2d<f32>;
@group(0) @binding(1) var reflect_tex: texture_2d<f32>;
@group(0) @binding(2) var room_tex: texture_2d<f32>;
@group(0) @binding(3) var gate_tex: texture_2d<f32>;
@group(0) @binding(4) var<uniform> sim: Simulate;
// The blurred reflectance the correction divides by (`correction_photo`), by uv
// like the final pass reads it.
@group(0) @binding(5) var blur_tex: texture_2d<f32>;
@group(0) @binding(6) var blur_sampler: sampler;

@fragment
fn fs_simulate(in: VsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let dials = sim.dials;
    let output = i32(sim.wall.z);
    let room_photo = textureLoad(room_tex, px, 0).rgb;
    let room = room_photo * sim.wall.y;
    let reflectance = textureLoad(reflect_tex, px, 0).rgb;
    let light = textureLoad(light_tex, px, 0).rgb;
    let intended = wall_sent(light, 1.0, dials);
    // The projector's final pass corrects what it sends; the ideal is still judged on
    // the uncorrected light, so `delta_e` says how close the correction lands.
    var projected = light;
    if (sim.correct.x > 0.0) {
        let blurred = textureSampleLevel(blur_tex, blur_sampler, in.uv, 0.0).rgb;
        projected = wall_compensate(light, blurred, sim.correct.x, sim.wall.x, dials);
    }
    let sent = wall_sent(projected, 1.0, dials) * textureLoad(gate_tex, px, 0).r;
    var rgb: vec3<f32>;
    switch output {
        // The same light on a perfect neutral wall: what the wall is judged against.
        case 1: { rgb = wall_shoulder(intended + room, 1.0); }
        case 2: { rgb = intended; }
        case 3: { rgb = sent; }
        case 4: { rgb = sent * wall_transfer(reflectance, 1.0, sim.wall.x, dials); }
        case 5: { rgb = room; }
        default: { rgb = wall_seen(sent, room_photo, reflectance, 1.0, sim.wall.x, sim.wall.y, dials); }
    }
    return vec4<f32>(rgb, 1.0);
}
