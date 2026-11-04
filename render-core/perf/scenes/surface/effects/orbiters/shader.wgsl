// orbiters — comets of light with momentum, circling each region's centre.
// Library generator, and the first user of slots (shader-memory K12, `fn tick`).
// Audio: drive `kick` (a low-band onset flings the swarm outward).
//
// Each comet is one slot: (position, velocity) in its region's own box, 0..1 on both
// axes, so a tall window gets a tall orbit. `tick` integrates them once a frame:
// softened gravity toward the box centre (orbits that overshoot and slingshot), a
// slow private wobble per comet (`wander`, so orbits trade energy instead of
// repeating), drag, a soft wall near the box edge, and on a kick an outward push.
// `effect()` draws each comet as a hot head and a tapered tail along its velocity.
//
// Per region: slot i belongs to region i % region_count() as its comet
// i / region_count(); a region past slot 63 draws nothing. `speed` scales the
// integration step, so riding it never jumps (the state integrates it).
//
// Surface (f_param 10–12, the map trio, all in `effect()`: `tick` runs with the first
// region's params, so it can't place a map read per region): Mask / Reveal light by
// the picked map; Torch makes each comet a lamp: the map's white lights up around it
// as it passes (the wall's lines flare where the swarm flies); Warp bends the comets'
// paths on screen round the map's shapes, a lens of the wall's relief.

const TAU = 6.2831853;
const SOFT2 = 0.0036;    // gravity softening (0.06 of the box), so a close pass can't blow up
const VMAX = 3.0;        // boxes per second
const EDGE = 0.44;       // the soft wall starts this far from the centre
const G0 = 0.03;         // pull 1: a comet at 0.3 circles in ~6 s

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn hash3u(a: u32, b: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(a, b, 977u))) * 2.3283064e-10;
}

// Comets per region: the `count` dial, as many as 64 slots allow.
fn per_region() -> u32 {
    let rc = max(region_count(), 1u);
    return min(u32(clamp(f_param(0u), 1.0, 64.0) + 0.5), max(64u / rc, 1u));
}

// A comet's start: on a ring round the centre, moving at about circular speed, most
// one way round and a few the other.
fn spawn(i: u32) -> vec4<f32> {
    let h = hash3u(i, 11u);
    let h2 = hash3u(i, 29u);
    let a = h.x * TAU;
    let r = 0.12 + 0.26 * h.y;
    let dir = select(1.0, -1.0, h.z > 0.8);
    let g = G0 * max(f_param(2u), 0.05);
    let v = sqrt(g) * r * pow(r * r + SOFT2, -0.75) * (0.75 + 0.5 * h2.x);
    return vec4<f32>(0.5 + vec2<f32>(cos(a), sin(a)) * r, vec2<f32>(-sin(a), cos(a)) * v * dir);
}

fn tick(i: u32) -> vec4<f32> {
    // Every slot steps; its fate (gone past `count`, newborn, moving) is picked last.
    let s = slot(i);
    let live = i / max(region_count(), 1u) < per_region();
    // Seed on the first tick after a clear, and a comet the count dial just added.
    let fresh = slots_age() == 0u || all(s == vec4<f32>(0.0));
    let speed = max(f_param(1u), 0.0);
    let g = G0 * f_param(2u);
    let wander = f_param(3u);
    let kick = f_param(4u) * state.onset_low;
    let drag = f_param(5u);
    let h = hash3u(i, 53u);
    let t = state.time % 3600.0;
    var p = s.xy;
    var v = s.zw;
    // Two half steps: a close pass round the centre stays smooth at 1/15 s.
    let dt = state.dt * speed * 0.5;
    let keep = exp(-drag * dt);
    let push = wander * 0.25 * vec2<f32>(sin(t * (0.31 + 0.4 * h.x) + h.y * TAU), cos(t * (0.27 + 0.4 * h.z) + h.x * TAU));
    for (var k = 0; k < 2; k++) {
        let d = p - vec2<f32>(0.5);
        let inv = inverseSqrt(dot(d, d) + SOFT2);
        var a = d * inv * (kick * 0.5 - g * inv * inv) + push;
        a -= 6.0 * sign(d) * max(abs(d) - vec2<f32>(EDGE), vec2<f32>(0.0));
        v = (v + a * dt) * keep;
        v *= min(1.0, VMAX * inverseSqrt(max(dot(v, v), 1e-12)));
        p += v * dt;
    }
    let next = select(vec4<f32>(p, v), spawn(i), fresh);
    return select(vec4<f32>(0.0), next, live);
}

// ── The surface-map trio: f_param 10 map (catalog index), 11 mode, 12 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_TORCH: u32 = 2u;
const M_WARP: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(10u) + 0.5), uv, blur);
}
// The field's rise over `e` canvas heights rightward and downward (one-sided, three
// reads at blur `e`), and the field itself in z.
fn sm_slope(uv: vec2<f32>, e: f32) -> vec3<f32> {
    let f0 = sm_field(uv, e);
    let fx = sm_field(uv + vec2<f32>(e * state.resolution.y / max(state.resolution.x, 1.0), 0.0), e);
    let fy = sm_field(uv + vec2<f32>(0.0, e), e);
    return vec3<f32>(fx - f0, fy - f0, f0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    let r = region_index();
    let rc = max(region_count(), 1u);
    if (r >= 64u) {
        return vec4<f32>(0.0);
    }
    let size = max(f_param(6u), 0.5);
    let tail = max(f_param(7u), 0.0) * max(f_param(1u), 0.05);
    let glow = f_param(8u);
    let gain = f_param(9u);
    let head = c_param(0u).rgb * c_param(0u).rgb;
    let trail = c_param(1u).rgb * c_param(1u).rgb;

    let b = region_bbox();
    let box = max(b.zw - b.xy, vec2<f32>(1e-6));
    let px = box * state.resolution.xy;        // the box in pixels
    var q = (uv - b.xy) / box;                 // this pixel in the box, 0..1
    let sm_mode = u32(f_param(11u) + 0.5);
    let sm_amt = clamp(f_param(12u), 0.0, 1.0);
    // The map: one read (Mask, Reveal, Torch) or three (Warp's slope), none at amount 0.
    var sm_f = 1.0;
    var torch = 0.0;      // the torch's strength (0 = off)
    var torch_r = 1.0;    // its falloff, pixels
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let sl = sm_slope(uv, 0.03);
            q -= sl.xy * vec2<f32>(state.resolution.y / max(state.resolution.x, 1.0), 1.0) * (0.2 * sm_amt) / box;
        } else {
            sm_f = sm_field(uv, select(0.003, 1.5 / max(state.resolution.y, 1.0), sm_mode == M_TORCH));
            if (sm_mode == M_TORCH) {
                torch = sm_f * sm_amt;
                torch_r = max(size * 6.0, 0.035 * state.resolution.y);
            }
        }
    }
    var col = vec3<f32>(0.0);
    let n = per_region();
    for (var j = 0u; j < n; j++) {
        let i = r + j * rc;
        if (i >= 64u) {
            break;
        }
        let s = slot(i);
        let d = (q - s.xy) * px;               // head → pixel, pixels
        let tv = -s.zw * tail * px;            // the tail, pixels (where it was `tail` s ago)
        var reach = size * 8.0 + length(tv);
        if (torch > 0.0) {
            reach = max(reach, torch_r * 4.0);
        }
        if (dot(d, d) > reach * reach) {
            continue;
        }
        let along = clamp(dot(d, tv) / max(dot(tv, tv), 1e-6), 0.0, 1.0);
        let dist = length(d - tv * along);
        let rr = size * (1.0 - 0.75 * along);
        let fade = (1.0 - along) * (1.0 - along);
        let x = dist / rr;
        let core = exp(-x * x * 1.5) + 1.2 * exp(-x * x * 10.0) * (1.0 - along);
        let halo = glow * 0.3 * exp(-dist / (size * 3.0)) * (1.0 - along);
        // Faster comets burn a little brighter; each its own warmth.
        let hot = 0.7 + 0.3 * smoothstep(0.1, 1.2, length(s.zw * px) / max(px.y, 1.0));
        let tint = mix(head, trail, clamp(along * 1.4 + 0.25 * hash3u(i, 71u).x, 0.0, 1.0));
        col += tint * (core * fade + halo) * hot;
        if (torch > 0.0) {
            // The comet's lamp on the map's white, round its head.
            col += head * (torch * 1.6 * exp(-length(d) / torch_r)) * hot;
        }
    }
    // Roll off rather than clip where heads cross.
    col = col / (1.0 + 0.25 * max(col - vec3<f32>(1.0), vec3<f32>(0.0)));
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    let a = clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0);
    return vec4<f32>(col, a) * (mask * gain);
}
