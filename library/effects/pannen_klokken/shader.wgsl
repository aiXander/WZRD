// pannen_klokken: the four window posts ring the old year out in plain hunt on four bells.
// Floats: 0 pace, 1 ring, 2 reach, 3 hue, 4 spread, 5 grain, 6 gain, 7-9 trio.
#import color
#import noise
#import maps
// The Pannenhuis room on its 1376x768 canvas.
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
// Where the ceiling meets the curtain, every 86 px.
const CEIL_Y = array<f32, 17>(80.0, 93.0, 107.0, 114.0, 119.0, 124.0, 128.0, 128.0, 126.0, 124.0, 121.0, 114.0, 107.0, 100.0, 90.0, 74.0, 58.0);
fn ceil_y(x: f32) -> f32 {
    let k = clamp(x / 86.0, 0.0, 15.999);
    let i = u32(k);
    return mix(CEIL_Y[i], CEIL_Y[i + 1u], fract(k));
}
// Eight rows, each a neighbour swap from the one before; the ninth would be the first again.
const HUNT = array<u32, 32>(0u,1u,2u,3u, 1u,0u,3u,2u, 1u,3u,0u,2u, 3u,1u,2u,0u, 3u,2u,1u,0u, 2u,3u,0u,1u, 2u,0u,3u,1u, 0u,2u,1u,3u);
const POST = array<f32, 4>(138.0, 506.0, 868.0, 1245.0);
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let bps = state.bpm / 60.0 * f_param(0u);
    // 36 blows' time: four pairs of rows, each eight blows and one breath.
    let beats = state.time * bps;
    let now = beats - 36.0 * floor(beats / 36.0);
    let ring = mix(0.35, 2.6, f_param(1u));
    let reach = mix(70.0, 330.0, f_param(2u)) * (0.9 + 0.35 * state.audio_low);
    let wob = (vnoise(p * 0.009 + vec2<f32>(0.0, state.time * 0.13)) - 0.5) * 90.0;
    var col = vec3<f32>(0.0);
    for (var k = 0u; k < 9u; k = k + 1u) {
        let at = floor(now) - f32(k);
        let slot_t = at - 36.0 * floor(at / 36.0);
        let pair = floor(slot_t / 9.0);
        let inpair = slot_t - pair * 9.0;
        if (inpair > 7.5) { continue; }                 // the breath
        let b = HUNT[u32(pair) * 8u + u32(inpair)];
        let age = (now - at) / bps;                      // seconds since the pull
        let blow = select(1.0, 0.45, (pair * 9.0 + inpair) % 9.0 >= 4.0);   // half-muffled: every second row is the veiled echo
        let env = exp(-age / ring * 1.8) * smoothstep(0.0, 0.05, age) * blow;
        if (env < 0.01) { continue; }
        let c = POST[b];
        let hue = 0.95 - f32(b) * mix(0.0, 1.5, f_param(4u)) + f_param(3u);   // ember, pink, violet, blue
        // The rope: a slug of light pulled up the post.
        let head = 780.0 - 760.0 * (1.0 - exp(-age * 5.0));
        let dx = abs(p.x - c);
        let post = 1.0 - smoothstep(40.0, 60.0, dx);
        let below = smoothstep(-70.0, 30.0, p.y - head);
        let tail = exp(-max(p.y - head, 0.0) / 420.0);
        let hot = max(oklch(0.80, 0.17, hue + 0.25), vec3<f32>(0.0));
        let deep = max(oklch(0.52, 0.26, hue - 0.35), vec3<f32>(0.0));
        col += mix(deep, hot, tail * env) * post * below * env * (0.25 + 1.3 * tail);
        // The bell: a wide soft halo with a dark heart, opening above the post.
        let o = vec2<f32>(p.x - c, (p.y - 90.0) * 1.35);
        let r = length(o) + wob;
        let w = reach * (0.35 + 0.65 * (1.0 - exp(-age * 2.2)));
        let halo = exp(-pow((r - w * 0.62) / (w * 0.42), 2.0)) * (1.0 - smoothstep(380.0, 470.0, p.y));
        let mixr = smoothstep(0.25, 1.15, r / w);
        col += mix(hot, deep, mixr) * halo * env * 1.25;
    }
    let g = blue_noise(p + floor(state.time * 14.0) * vec2<f32>(17.0, 29.0)).x;
    col *= mix(1.0, 0.45 + 1.1 * g, f_param(5u) * 0.8);
    col = (1.0 - exp(-max(col, vec3<f32>(0.0)) * 1.25)) * f_param(6u);
    col = surface_trio(col, uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
