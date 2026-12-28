// pannen_dakpan: the Pannenhuis logo is a roof. Its tile, measured off the poster (146 wide,
// 178.6 between columns, 335.8 between rows, every second column upside down), laid without end.
// Floats: 0 mode, 1 size, 2 speed (integrated), 3 glaze, 4 hue, 5 round, 6 kick, 7 gain, 8-10 trio.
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
const PITCH: vec2<f32> = vec2<f32>(178.6, 335.8);
// Signed distance (poster px, + inside) to a tile whose cap starts at y 0 and points up.
fn tile_sd(q: vec2<f32>) -> f32 {
    let side = 73.0 - abs(q.x);
    var d = side;
    if (q.y < 73.0) { d = 73.0 - length(q - vec2<f32>(0.0, 73.0)); }
    return min(d, length(q - vec2<f32>(0.0, 366.5)) - 79.5) * step(-1.0, 366.5 - q.y) - 50.0 * step(366.5, q.y);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let mode = u32(f_param(0u) + 0.5);
    let t = i_param(2u);
    let p = uv * CANVAS;
    var size = f_param(1u);
    var q = p / size;
    var emblem = 1.0;
    var bay = 0.0;
    if (mode == 2u) {
        // Emblems of 6 x 3 tiles filling the ceiling's height, one above every bay.
        let w = 1376.0 / 6.0;
        bay = floor(p.x / w);
        let mid = (bay + 0.5) * w;
        size = min(ceil_y(mid - 50.0), ceil_y(mid + 50.0)) * 0.94 / 1142.0;
        q = vec2<f32>((p.x - mid) / size + 535.8, (p.y - ceil_y(mid) * 0.5) / size + 571.0);
        emblem = step(0.0, q.x) * step(q.x, 1071.6);
    } else {
        q.y += 40.0;
    }
    let col_i = floor(q.x / PITCH.x);
    let odd = col_i - 2.0 * floor(col_i / 2.0);
    let x = q.x - (col_i + 0.5) * PITCH.x;
    var best = -50.0; var id = vec2<f32>(col_i, 0.0); var ly = 0.0; var shown = 1.0;
    // The roof is laid tile by tile: a tile may still hang above its place.
    let y0 = q.y - odd * 135.0;
    let base = floor(y0 / PITCH.y);
    for (var k = -1.0; k <= 1.0; k += 1.0) {
        let row = base + k;
        if (mode == 2u && (row < 0.0 || row > 2.0)) { continue; }
        var drop = 0.0; var on = 1.0;
        if (mode == 1u) {
            let when = fract(t * 0.11) * 2.6 - (abs(col_i * PITCH.x * size - 688.0) / 1376.0 + (row * 0.12) + hash22(vec2<f32>(col_i + 50.0, row + 50.0)).x * 0.25);
            let in_ = 1.0 - pow(1.0 - clamp(when * 3.0, 0.0, 1.0), 3.0);
            let out_ = pow(clamp((when - 1.25) * 3.0, 0.0, 1.0), 3.0);
            drop = (in_ - 1.0) * 300.0 + out_ * 300.0;
            on = smoothstep(0.0, 0.25, in_) * (1.0 - smoothstep(0.7, 1.0, out_));
        }
        let yy = y0 - row * PITCH.y - drop;
        var d = 0.0;
        if (odd < 0.5) { d = tile_sd(vec2<f32>(x, yy)); }
        else { d = tile_sd(vec2<f32>(x, 335.0 - yy)); }
        if (on > 0.01 && d > best) { best = d; id = vec2<f32>(col_i, row); ly = yy; shown = on; }
    }
    let aa = 0.9 / size;
    let fill = smoothstep(-aa, aa, best) * shown * emblem;
    if (fill <= 0.0) { return vec4<f32>(0.0); }
    // A glazed half pipe: the light slides round it.
    let nx = x / 74.0;
    let nz = sqrt(max(1.0 - nx * nx, 0.0));
    let h = hash22(id + vec2<f32>(200.0 + bay * 11.0, 100.0));
    let place = (id.x * 0.11 + id.y * 0.23) * 1.0;
    let sweep = sin(t * 0.7 + place * 2.0);
    let shade = mix(1.0, 0.18 + 0.82 * pow(max(nz * 0.75 + nx * sweep * 0.65, 0.0), 1.3), f_param(5u));
    let gloss = pow(max(1.0 - abs(nx - sweep * 0.6) * 1.9, 0.0), 6.0) * f_param(5u);
    // Colour rolls through the roof in broad weather fronts: ember, pink, lilac, deep blue.
    let front = vnoise(vec2<f32>(id.x * 0.33 - t * 0.35, id.y * 0.5 + t * 0.12)) + 0.22 * (h.x - 0.5);
    let k = smoothstep(0.15, 0.85, front);
    let c = max(oklch(mix(0.78, 0.42, k), mix(0.17, 0.22, sin(k * 3.14)), 1.15 - 2.6 * k + f_param(4u)), vec3<f32>(0.0));
    let body = mix(vec3<f32>(0.92, 0.9, 0.86), c, f_param(3u));
    var level = 0.35 + 0.65 * smoothstep(0.25, 0.7, vnoise(vec2<f32>(id.x * 0.5 + t * 0.4, id.y * 0.8 - t * 0.55) + 40.0));
    if (mode == 2u) {
        // The emblem's tiles take turns; most of it is always up, so it reads.
        let turn = fract(t * 0.35 + bay * 0.17 - (id.x + id.y * 2.0) * 0.07);
        level = 0.45 + 0.55 * smoothstep(0.0, 0.08, turn) * (1.0 - smoothstep(0.35, 0.9, turn));
    }
    let px = (id.x + 0.5) * PITCH.x * size;
    let far = abs(select(px, p.x, mode == 2u) - 688.0) / 688.0 + id.y * 0.05;
    let wave = exp(-pow((far - (1.0 - state.onset_low) * 1.2) * 6.0, 2.0)) * state.onset_low;
    var col = body * shade * level * (0.8 + 0.2 * h.y);
    col += vec3<f32>(1.0, 0.96, 0.9) * gloss * 0.45 * level;
    col *= 1.0 + wave * f_param(6u) * 1.6;
    col = max(col, vec3<f32>(0.0)) * fill * f_param(7u);
    col = surface_trio(col, uv, 8u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
