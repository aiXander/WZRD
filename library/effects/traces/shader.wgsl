// traces — a generator: data moving through the wall. A sparse grid of horizontal and
// vertical lanes, each lane a thin dim track carrying packets of light (a bright head, a
// fading tail) at its own speed and direction; where two live lanes cross, a node flares
// as packets pass. Lanes switch on and off slowly, so the circuit keeps rewiring itself.
// Canvas-aligned and continuous across regions, so it reads as one network on the
// building and follows its horizontals and verticals.
// Audio: `kick` (on the low-band onset a ring leaves each region's centre and lights the
// whole grid as it passes; 0 = none).

const TAU: f32 = 6.2831853;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
struct Lane {
    track: f32,   // the lane's thin line, 0..1
    packet: f32,  // packet light on this pixel
    live: f32,    // how switched-on the lane is, 0..1
};

// One family of lanes. `across` is the coordinate that picks the lane (y for rows),
// `along` runs down it. `lw` is one projector pixel in grid cells.
fn lane(across: f32, along: f32, lw: f32, t: f32, salt: f32, density: f32, thick: f32, packets: f32, tail: f32) -> Lane {
    var o: Lane;
    let id = floor(across);
    let h = hash22(vec2<f32>(id, salt));
    // Each lane lives for a while, fades out, and the slot re-rolls: the grid rewires.
    let cyc = t * 0.04 * (0.6 + 0.8 * h.y) + h.x;
    let epoch = floor(cyc);
    let roll = hash22(vec2<f32>(id + epoch * 131.0, salt + 7.0));
    let env = sin(3.14159 * fract(cyc));
    // A lane runs in segments with gaps, like real traces, not wall to wall.
    let sl = along / 9.0 + h.y * 5.0;
    let sid = floor(sl);
    let sh = hash22(vec2<f32>(sid + id * 7.0, salt + 3.0 + epoch));
    let sf = fract(sl);
    let gap = 0.25 * sh.y;
    let seg = select(0.0, smoothstep(0.0, 0.02, sf) * (1.0 - smoothstep(1.0 - gap - 0.02, 1.0 - gap, sf)), sh.x < 0.8);
    o.live = select(0.0, smoothstep(0.0, 0.35, env), roll.x < density) * seg;
    let fy = abs(fract(across) - 0.5);
    let half = 0.5 * thick * lw;
    o.track = 1.0 - smoothstep(half, half + lw, fy);
    // Packets: cells along the lane, about half of them hold one.
    let dir = select(-1.0, 1.0, roll.y > 0.5);
    let v = 0.8 + 2.2 * h.y;
    let u = along * 0.5 * packets - dir * t * v + h.x * 17.0;
    let pid = floor(u);
    let ph = hash22(vec2<f32>(pid, id + salt * 3.0));
    var q = fract(u);
    if (dir < 0.0) { q = 1.0 - q; }
    let tl = smoothstep(1.0 - tail * (0.4 + 0.6 * ph.y), 1.0, q);
    let head = 1.0 - smoothstep(0.975, 1.0, q);
    o.packet = select(0.0, tl * tl * head, ph.x < 0.55);
    return o;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let cells = f_param(0u);
    let density = f_param(1u);
    let speed = f_param(2u);
    let packets = f_param(3u);
    let tail = f_param(4u);
    let thick = f_param(5u);
    let hue_rows = f_param(6u);
    let hue_cols = f_param(7u);
    let kick = f_param(8u);
    let gain = f_param(9u);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let p = vec2<f32>(uv.x * aspect, uv.y) * cells;
    let lw = cells / max(state.resolution.y, 1.0);
    let t = (state.time * speed) % 4096.0;

    let row = lane(p.y, p.x, lw, t, 11.0, density, thick, packets, tail);
    let col = lane(p.x, p.y, lw, t * 0.9 + 3.0, 29.0, density, thick, packets, tail);

    // Nodes where two live lanes cross: a small square pad that flares with passing packets.
    let f = abs(fract(p) - vec2<f32>(0.5));
    let pad = 1.0 - smoothstep(0.09, 0.09 + lw, max(f.x, f.y));
    let ring_pad = pad * (1.0 - (1.0 - smoothstep(0.05, 0.05 + lw, max(f.x, f.y))));
    let both = row.live * col.live;
    let node = both * (ring_pad * 0.5 + pad * (row.packet + col.packet) * 2.0);

    // A kick: a ring leaves the region's centre and lights every track it crosses.
    let r = length((uv - region_centroid()) * vec2<f32>(aspect, 1.0));
    let front = r - state.beat_phase * 1.1;
    let ring = exp(-front * front * 120.0) * state.onset_low * kick;

    let dim = 0.07;
    let e_row = row.track * (row.live * (dim + row.packet * 2.2) + ring);
    let e_col = col.track * (col.live * (dim + col.packet * 2.2) + ring);
    let c_row = oklch(0.78, 0.15 * (1.0 - 0.6 * min(row.packet, 1.0)), hue_rows);
    let c_col = oklch(0.78, 0.15 * (1.0 - 0.6 * min(col.packet, 1.0)), hue_cols);
    var c = c_row * e_row + c_col * e_col + oklch(0.92, 0.05, 0.5 * (hue_rows + hue_cols)) * node;
    c = vec3<f32>(1.0) - exp(-c * 1.3);
    c = max(c, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(c, clamp(max(c.r, max(c.g, c.b)), 0.0, 1.0));
}
