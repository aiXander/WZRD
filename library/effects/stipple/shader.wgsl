// stipple — the image as scattered points of light.
// Library footage effect. Audio: drive `size` (or `twinkle`).
//
// One point per cell of a jittered grid: an organic, fixed screen (a Worley
// field) that the clip moves through, so boil only breathes the marks and no
// cell ever pops. Each pixel reads a small blurred tone and asks its 3×3
// neighbouring points how big their mark is there: `mark` 0 round dots
// (pointillism), 1 four-point stars whose cross flares add up as light (the
// image drawn in stars), 2 short strokes laid along the image's contours
// (hatching). Tone 0 gives no mark at all, so black stays black. `twinkle`
// breathes each point on its own slow phase: never a global flicker.
// Surface (`map`, `map_mode`, `map_amount`), one read only while the fader is
// up: Mask / Reveal gate the marks; Density thins the points where the map is
// dark (each point shrinks away at its own threshold, so the fader never pops);
// Flow reads `surface_flow` instead: dots stretch into dashes, stars and
// strokes turn to run along the wall's grain (mortar, planks, carvings).

// The one place this effect reads its clip. Post-gig chain re-cut: swap
// `sample_image` for `sample_prev` here and nowhere else.
fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

// A flipped clip's box has its min edge past its max edge.
fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }
// Neighbour reads clamp into the box, or its edge pulls in a dark seam.
fn tap(uv: vec2<f32>) -> vec4<f32> { return fx_in(clamp(uv, box_lo(), box_hi())); }

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn hash32(cell: vec2<f32>) -> vec3<f32> {
    let c = vec2<i32>(cell) + vec2<i32>(32768);
    return vec3<f32>(pcg3d(vec3<u32>(u32(c.x), u32(c.y), 977u))) * 2.3283064e-10;
}

// The colour at full brightness, so a dim point still shows its hue.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

const TAU: f32 = 6.2831853;

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let size = max(f_param(0u), 3.0);
    let mark = round(f_param(1u));
    let jitter = clamp(f_param(2u), 0.0, 1.0);
    let fill = max(f_param(3u), 0.05);
    let curve = max(f_param(4u), 0.1);
    let blacks = clamp(f_param(5u), 0.0, 0.9);
    let twinkle = clamp(f_param(6u), 0.0, 1.0);
    let flare = max(f_param(7u), 0.0);
    let colour = clamp(f_param(8u), 0.0, 1.0);
    let gain = f_param(9u);
    let map_mode = round(f_param(11u));
    let amount = clamp(f_param(12u), 0.0, 1.0);

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res / size;                 // in cells
    // tone: a ring blur about a third of a cell wide
    let r = vec2<f32>(size * 0.33) / res;
    let c0 = fx_in(uv).rgb;
    let c1 = tap(uv + vec2<f32>(r.x, r.y)).rgb;
    let c2 = tap(uv + vec2<f32>(-r.x, r.y)).rgb;
    let c3 = tap(uv + vec2<f32>(r.x, -r.y)).rgb;
    let c4 = tap(uv + vec2<f32>(-r.x, -r.y)).rgb;
    let rgb = max((c0 * 2.0 + c1 + c2 + c3 + c4) / 6.0, vec3<f32>(0.0));
    let w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let raw = sqrt(max(dot(rgb, w), 0.0));
    let tone = pow(clamp((raw - blacks) / max(1.0 - blacks, 1e-3), 0.0, 1.0), curve);
    if (tone <= 0.0) { return vec4<f32>(0.0); }

    // contour tangent for strokes, from the four ring taps
    let l1 = dot(c1, w); let l2 = dot(c2, w); let l3 = dot(c3, w); let l4 = dot(c4, w);
    let g = vec2<f32>((l1 + l3) - (l2 + l4), (l1 + l2) - (l3 + l4));
    var tang = select(vec2<f32>(1.0, 0.0), normalize(vec2<f32>(-g.y, g.x)), dot(g, g) > 1e-10);

    // Surface: one read while the fader is up.
    var lift = 1.0;                      // Mask / Reveal
    var thin = 1.0;                      // Density: the share of points kept
    var ax = vec2<f32>(1.0, 0.0);        // Flow: the mark frame's long axis
    var stretch = 1.0;                   // Flow: dots drawn this many times longer
    let density = amount > 0.0 && map_mode > 1.5 && map_mode < 2.5;
    let flow = amount > 0.0 && map_mode > 2.5;
    if (amount > 0.0) {
        if (map_mode < 2.5) {
            let f = conditioning_field(u32(f_param(10u)), uv, select(1.0, 2.0, density) * size / res.y);
            if (density) {
                thin = mix(1.0, f, amount);
            } else {
                lift = select(mix(1.0, f, amount), smoothstep(amount - 0.1, amount, f), map_mode > 0.5);
            }
        } else {
            let fl = surface_flow(uv, 2.0 * size / res.y);
            let w = amount * smoothstep(0.05, 0.35, fl.z);
            var fd = vec2<f32>(fl.x * res.x, fl.y * res.y);
            fd = select(vec2<f32>(1.0, 0.0), normalize(fd), dot(fd, fd) > 1e-12);
            // strokes: turn the contour tangent toward the grain (the grain's sign is arbitrary)
            let tf = select(-fd, fd, dot(fd, tang) >= 0.0);
            tang = normalize(mix(tang, tf, w) + vec2<f32>(1e-5, 0.0));
            // dots and stars: a frame turned to the grain, folded to the nearest quarter turn
            var q4 = select(fd, vec2<f32>(fd.y, -fd.x), abs(fd.y) > abs(fd.x));
            q4 = select(q4, -q4, q4.x < 0.0);
            ax = normalize(mix(vec2<f32>(1.0, 0.0), q4, w));
            stretch = 1.0 + 1.4 * w;
        }
    }

    let aa = 1.0 / size;                     // a projector pixel, in cells
    let t = state.time % 3600.0;
    let base = floor(p);
    var light = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let cell = base + vec2<f32>(f32(i), f32(j));
            let h = hash32(cell);
            let pt = cell + 0.5 + (h.xy - 0.5) * jitter;
            var d = p - pt;
            // each point breathes on its own slow phase (0.15–0.45 Hz)
            let tw = 1.0 - twinkle * (0.5 + 0.5 * sin(t * TAU * (0.15 + 0.3 * h.z) + h.x * TAU));
            var v = tone * tw;
            if (density) {
                // each point leaves at its own threshold, shrinking: never a pop
                let k = fract(h.x * 7.31 + h.y * 3.17);
                v *= clamp((thin * 1.2 - k) / 0.2, 0.0, 1.0);
            }
            if (flow && mark < 1.5) {
                d = vec2<f32>(dot(d, ax), dot(d, vec2<f32>(-ax.y, ax.x)));
                // a dash of about the dot's area, kept inside the 3×3 search
                if (mark < 0.5) { d = d * vec2<f32>(1.0 / stretch, sqrt(stretch)); }
            }
            var m = 0.0;
            if (mark < 0.5) {
                // dot: area tracks tone; biased so v 0 is no dot
                let rad = sqrt(v) * 0.62 * fill;
                m = clamp((rad - length(d)) / aa + 0.5, 0.0, 1.0) * step(1e-4, v);
            } else if (mark < 1.5) {
                // star: a core, a soft halo and two thin flares, all adding as
                // light (arms stay under a cell: the 3×3 search reaches that far)
                let core = sqrt(v) * 0.2 * fill;
                let ad = abs(d);
                let len = length(d);
                let arm = min((0.35 + 0.6 * v) * fill * (0.55 + 0.6 * h.z), 1.0);
                let th = aa * 0.75;
                let fx = max(1.0 - ad.x / arm, 0.0) * clamp(1.0 - ad.y / th, 0.0, 1.0);
                let fy = max(1.0 - ad.y / arm, 0.0) * clamp(1.0 - ad.x / th, 0.0, 1.0);
                let disc = clamp((core - len) / aa + 0.5, 0.0, 1.0);
                let halo = pow(max(1.0 - len / (0.5 * fill), 0.0), 3.0) * 0.35;
                m = (disc + v * (flare * (fx * fx + fy * fy) + halo)) * step(1e-4, v) * (0.5 + 0.5 * h.y + 0.5 * v);
            } else {
                // stroke along the contour: length 0.9 cell, width from tone
                let along = dot(d, tang);
                let across = dot(d, vec2<f32>(-tang.y, tang.x));
                let half = 0.42 * fill;
                let wid = (0.04 + 0.22 * v) * fill;
                let ex = max(abs(along) - half, 0.0);
                let dist = length(vec2<f32>(ex, across));
                m = clamp((wid - dist) / aa + 0.5, 0.0, 1.0) * step(1e-4, v) * (0.55 + 0.45 * v);
            }
            // stars add as light; dots and strokes are marks that may overlap
            light = select(max(light, m), light + m, mark > 0.5 && mark < 1.5);
        }
    }
    if (light <= 0.0) { return vec4<f32>(0.0); }
    let tint = c_param(0u).rgb;
    let hue = mix(tint * tint, hue_of(rgb), colour);
    // dots carry the image by area; keep a little of its level so darks recede
    var col = max(hue * light * (0.35 + 0.65 * tone), vec3<f32>(0.0));
    if (amount > 0.0) { col *= lift; }
    return vec4<f32>(col, min(max(col.r, max(col.g, col.b)), 1.0)) * (mask * gain);
}
