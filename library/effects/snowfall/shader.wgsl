// snowfall — snow falls, settles on the wall's roofs and ledges, then melts. Library
// generator. No audio: anything audio did to the flakes read as jitter on the wall
// (`gust`, f_param 11, is retired and hidden; `sparkle` is crystal glints, not audio).
//
// Grown from the crowd piece "Snowfall on the Château" (chateau-2026-11, fey). One
// cycle: a moment of bare wall, a storm builds (flakes first, then a speckled dusting
// that thickens into a blanket), stops, and the snow melts from the low edges up (wet,
// patchy, dripping); the last of it goes right as the cycle wraps. `speed` is integrated (1 = one 50.5 s cycle; 0 freezes the
// snow where it is, so the operator can hold a full blanket).
// The storm gets STORM_EXTRA seconds on top of the original 45 s cycle (the operator
// wanted the snowfall ~25 % longer); the melt keeps its old length in seconds, so a
// stored `melt` dial still means what it did.
//
// Where snow settles is the wall's call, baked once in `prepare` (it never changes):
//   R  how far below this pixel the nearest ledge top is (a protrusion: the surface a
//      little lower sits nearer than here; or a band top, which takes a LINE_CAP-thin cap;
//      without depth, a hard horizontal edge),
//      0..1 of REACH; 1 = no ledge within reach. A cap of thickness T covers every
//      pixel with R·REACH < T, so caps grow upward off each ledge as snow piles.
//   G  how much the surface faces up (depth normals): roofs, sills, bush tops. Without
//      a depth map: dark slate in the upper half (the original piece's guess).
//   B  broad fbm (drifts, melt order), A  the zone just under a ledge where melt drips.
// `effect()` only decides how much has fallen, how much has melted, and draws.
//
// Snow thickness h (0..~1.3) drives everything, so the start is gradual by
// construction: a pixel shows snow once h passes its own grain threshold (0.02–0.62,
// fine noise), so the first seconds are a sparse dusting that fills in, and thin snow
// is dim (the slate shows through) while deep snow is white. Melting thins h again, so
// the thin parts open up first and the deep banks go last.
//
// Flakes: 4 parallax layers of stateless cells (far: tiny, slow, dense; near: big,
// soft, fast, rare). Each column of cells falls at its own speed and offset, so no grid
// shows; wind slants them, every flake flutters on its own two sines.
//
// Surface trio (f_param 8–10): Mask / Reveal the light by the picked map; Pile makes
// snow settle where the map is white (on the wall too), instead of on the wall's own
// roofs and ledges.

const TAU: f32 = 6.2831853;
const REACH: f32 = 0.05;      // the deepest cap the bake can see, canvas heights (≈ 38 px at 768)
const CYCLE: f32 = 50.5;      // seconds per cycle at speed 1 (descriptor wrap)
const STORM_EXTRA: f32 = 5.5; // seconds added before the melt (snowfall ≈ 22 s → 27.5 s at melt 0.41)
const LINE_CAP: f32 = 0.4;    // a painted band's cap, as a share of a real ledge's
const STORM_FULL: f32 = 0.5;  // the snowfall is full at this share of the time before the melt
const STORM_ONSET: f32 = 0.08; // the few flakes that show right after the bare wall, of full
const GAP: f32 = 1.0 / CYCLE;  // bare wall before the ramp (1 s)
const MELT_SEEN: f32 = 0.84;  // share of the melt math after which no snow is visible
const PILE_FROM: f32 = 0.3;   // snow starts to settle at this share (before the storm peaks)…
const PILE_FULL: f32 = 0.95;  // …and is fully piled at this one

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
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
}
fn fbm3(p0: vec2<f32>) -> f32 {
    var p = p0; var a = 0.5; var s = 0.0;
    for (var i = 0; i < 3; i = i + 1) {
        s += a * vnoise(p);
        p = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * p * 1.01 + vec2<f32>(3.1, 1.7);
        a *= 0.5;
    }
    return s / 0.875;
}
fn lum3(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
fn aspect_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x * state.resolution.x / max(state.resolution.y, 1.0), uv.y);
}
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// ── The bake: what the wall decides, once ─────────────────────────────────────────
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let px = 1.0 / max(state.resolution.y, 1.0);
    let has_depth = depth_bound();
    let d0 = surface_depth(uv - vec2<f32>(0.0, 2.0 * px), 0.002);
    // R holds the distance divided by how thick a cap that ledge takes (1 for a real step,
    // LINE_CAP for a painted band), so `effect()` covers R·REACH < T for both alike.
    let hx = vec2<f32>(8.0 / max(state.resolution.x, 1.0), 0.0);
    var best = 1.0;
    for (var k = 0; k <= 24; k = k + 1) {
        let o = f32(k) / 24.0;
        let q = uv + vec2<f32>(0.0, o * REACH);
        if (has_depth) {
            if (smoothstep(0.02, 0.07, surface_depth(q, 0.002) - d0) > 0.4) { best = min(best, o); }
            // A band's top: long, horizontal, lighter above than below (stone over a brick
            // course or a dark ledge). Blurred reads drop window bars and shutter slats, the
            // ±8 px check drops short edges, the polarity drops the band's underside. Thin cap.
            if (k <= 12) {
                var e = 1.0;
                for (var j = -1; j <= 1; j = j + 1) {
                    let qj = q + hx * f32(j);
                    let la = lum3(surface_lit(qj - vec2<f32>(0.0, 4.0 * px), 0.005));
                    let lb = lum3(surface_lit(qj + vec2<f32>(0.0, 4.0 * px), 0.005));
                    e = min(e, smoothstep(0.06, 0.16, la - lb));
                }
                // …over something that returns light: a pane's top frame over dark glass
                // passes every test above (it lit every window), glass reads ≈ 0 here.
                if (e > 0.5 && lum3(surface_albedo(q + vec2<f32>(0.0, 7.0 * px), 0.004)) > 0.35) {
                    best = min(best, o / LINE_CAP);
                }
            }
        } else {
            // No depth: every hard horizontal edge in the photo is a ledge.
            let la = lum3(surface_lit(q - vec2<f32>(0.0, 2.5 * px), 0.0006));
            let lb = lum3(surface_lit(q + vec2<f32>(0.0, 2.5 * px), 0.0006));
            if (smoothstep(0.22, 0.5, abs(la - lb)) > 0.62) { best = min(best, o); }
        }
    }
    let cov = surface_coverage(uv, 0.003);
    let alb = lum3(surface_albedo(uv, 0.004));
    var up = 0.0;
    if (has_depth) {
        up = smoothstep(0.035, 0.085, surface_normal(uv, 0.004).y);
    } else {
        up = (1.0 - smoothstep(0.12, 0.26, alb)) * (1.0 - smoothstep(0.40, 0.45, uv.y));
    }
    up *= cov;
    let p = aspect_uv(uv);
    let n1 = fbm3(p * 6.0);
    var drip = 0.0;
    if (has_depth) {
        let above = surface_depth(uv - vec2<f32>(0.0, 0.03), 0.01) - surface_depth(uv - vec2<f32>(0.0, 0.06), 0.01);
        drip = smoothstep(0.01, 0.06, above);
    }
    drip *= smoothstep(0.3, 0.6, alb) * (1.0 - up);
    return vec4<f32>(best, up, n1, drip);
}

// ── Flakes ────────────────────────────────────────────────────────────────────────
// One flake per occupied cell. `scale` cells per canvas height, `fall` canvas heights
// per second, `rad` radius in cells, `core` how much of it is solid (0 = a soft bokeh blob).
// Wind is a shear, never a scroll: columns lean along the fall direction (`wind` = sideways
// drift per unit of fall), so a flake stays in its own column for its whole fall. Scrolling
// x over time slid flakes across columns, each with its own speed and offset: they jumped.
// Nothing here multiplies time by a live value (audio, a ridden dial) for the same reason.
fn flakes(p: vec2<f32>, scale: f32, fall: f32, t: f32, dens: f32, seed: f32,
          wind: f32, flutter: f32, rad: f32, core: f32, spark: f32) -> f32 {
    var q = vec2<f32>(p.x - wind * p.y, p.y) * scale;
    let col = floor(q.x);
    let ch = hash22(vec2<f32>(col, seed * 131.0 + 7.0));
    q.y -= t * fall * scale * (0.75 + 0.5 * ch.x) - ch.y * 17.0;
    let cell = floor(q);
    let f = q - cell;
    let h = hash22(cell + vec2<f32>(seed * 37.0, seed * 11.0));
    if (h.x > dens) { return 0.0; }
    // Fade in, not pop, as the storm (or the `snowfall` dial) raises the density.
    let present = clamp((dens - h.x) / 0.03, 0.0, 1.0);
    let g = hash22(cell + vec2<f32>(101.0 + seed, 17.0));
    let aa = scale / max(state.resolution.y, 1.0);   // one projector pixel, in cells
    // Under ~1.2 px a moving dot twinkles as it crosses pixel centres: keep it that big,
    // dimmed to the light it would have carried.
    let r0 = rad * (0.6 + 0.6 * g.y);
    let r = max(r0, 1.2 * aa);
    let energy = min(r0 * r0 / (r * r), 1.0);
    let amp = 0.12 * flutter;
    let room = max(0.5 - r - amp - aa, 0.0);
    var c = vec2<f32>(0.5 + (fract(h.x * 7.13 + h.y) - 0.5) * 2.0 * room, 0.5 + (h.y - 0.5) * 2.0 * room);
    let w = 0.6 + 1.0 * g.x;
    c.x += amp * (0.7 * sin(t * w + g.y * TAU) + 0.3 * sin(t * w * 2.37 + h.y * TAU));
    c.y += amp * 0.25 * sin(t * w * 1.6 + g.x * TAU);
    let dv = f - c;
    let d = length(dv);
    let lit = 1.0 - smoothstep(r * core, r + aa, d);
    var v = lit * (0.65 + 0.35 * g.x);
    // Sparkle: about half the flakes are crystals that catch the light as they tumble,
    // a sharp flash (sin^24, ~0.15 s) every 1.5–5 s on each one's own phase: a hot core
    // plus, on flakes over ~1.5 px, a 4-point star.
    if (spark > 0.0) {
        let k = fract(h.y * 13.7 + g.x * 3.1);
        let gw = 1.3 + 2.8 * fract(g.x * 5.3 + h.y * 1.7);
        let gl = pow(max(sin(t * gw + k * TAU * 3.0), 0.0), 24.0) * step(k, 0.55);
        let hot = 1.0 - smoothstep(0.0, 0.6 * r + aa, d);
        // Arms taper to 0 before the cell edge, so a flash is never cut off by it.
        let arm = max(min(2.2 * r, min(min(c.x, 1.0 - c.x), min(c.y, 1.0 - c.y)) - aa), r);
        let star = (exp(-abs(dv.y) / (0.6 * aa)) * max(1.0 - abs(dv.x) / arm, 0.0)
                  + exp(-abs(dv.x) / (0.6 * aa)) * max(1.0 - abs(dv.y) / arm, 0.0))
                 * smoothstep(1.2, 2.0, r / aa);
        v += spark * gl * (2.5 * hot + 1.2 * star);
    }
    return v * energy * present;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let snowfall = f_param(1u);
    let flake_size = max(f_param(2u), 0.1);
    let wind = f_param(3u);
    let pile = f_param(4u);
    // `melt` is a share of the original 45 s cycle; STORM_EXTRA pushes it later in seconds.
    let melt_at = (clamp(f_param(5u), 0.2, 0.9) * (CYCLE - STORM_EXTRA) + STORM_EXTRA) / CYCLE;
    let sparkle = f_param(6u);
    let gain = f_param(7u);
    let sm_mode = u32(f_param(9u) + 0.5);
    let sm_amt = clamp(f_param(10u), 0.0, 1.0);
    let tc = c_param(0u).rgb;
    let tint = tc * tc;
    let px = 1.0 / max(state.resolution.y, 1.0);
    let tw = state.time % 2048.0;

    // ── The cycle ────────────────────────────────────────────────────────────────
    let ph = fract(i_param(0u) / CYCLE);
    // Everything before the melt is laid out as shares of that span (W = `melt`), so the
    // storm and the piling always fill it: fixed cycle positions squeezed them into a
    // second when the operator set `melt` low.
    let W = melt_at;
    let fill_end = PILE_FULL * W;
    // Snow is out of sight once it has melted to a sliver, at about MELT_SEEN of the melt
    // math (measured on fey), so the melt span runs past the wrap by that much: the last
    // visible snow goes right as the cycle restarts, not seconds before.
    let melt_end = melt_at + (1.0 - melt_at) / MELT_SEEN;
    // One clean cycle: GAP of bare wall, then a few flakes at once (STORM_ONSET) that
    // thicken steadily to full at STORM_FULL·W; the melt ends exactly at the wrap. (The
    // old smoothstep^1.5 sat near zero, then rushed in: it read as an abrupt start.)
    let su = clamp((ph - GAP) / max(STORM_FULL * W - GAP, 0.01), 0.0, 1.0);
    // It keeps falling on the finished pack into the melt's quiet start (nothing has
    // visibly thawed before ~mp 0.1) and dies away as the thaw shows (the operator found
    // the full-pack-and-no-snow stretch too long).
    let mp0 = clamp((ph - melt_at) / max((1.0 - melt_at) / MELT_SEEN, 0.05), 0.0, 1.0);
    let ramp = STORM_ONSET * smoothstep(0.0, 0.1, su) + (1.0 - STORM_ONSET) * pow(su, 1.7);
    let storm = ramp * (1.0 - smoothstep(0.08, 0.22, mp0));
    // Snow settles from PILE_FROM·W (before the storm peaks), easing in, then growing
    // steadily to full at fill_end. (A smoothstep here is steepest mid-way: the ledges
    // went from specks to solid in ~2 s.)
    let x = clamp((ph - PILE_FROM * W) / max(fill_end - PILE_FROM * W, 0.02), 0.0, 1.0);
    let fallen = x * (0.3 + 0.7 * x);
    let mp = clamp((ph - melt_at) / max(melt_end - melt_at, 0.05), 0.0, 1.0);

    // ── What the wall decided ────────────────────────────────────────────────────
    let bake = sample_prepared(uv, 0.0);
    let n1 = bake.b;
    let p = aspect_uv(uv);
    let n2 = vnoise(p * 140.0);
    let grain = hash22(floor(uv * state.resolution.xy) + vec2<f32>(3.0, 91.0)).x;
    var up = bake.g;
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        sm_f = conditioning_field(u32(f_param(8u) + 0.5), uv, 0.002);
        if (sm_mode == 2u) { up = mix(up, sm_f, sm_amt); }
    }

    // Melt: low on the wall first, in broad patches.
    let ml = clamp(mp * 1.9 - 0.5 * n1 - 0.4 * (1.0 - uv.y), 0.0, 1.0);
    let keep = 1.0 - ml;
    // Spread over most of the fill, so the roof goes dusting → patchy → blanket steadily.
    let thr = 0.02 + 0.6 * (0.6 * n2 + 0.4 * grain);

    // Upward surfaces: a blanket that lines the tile courses first, then buries them.
    let hR = up * fallen * (0.7 + 0.6 * n1) * keep - 0.12 * ml;
    let covR = smoothstep(thr, thr + 0.07, hR);
    let course = fract(uv.y * 56.0 + 0.8 * n1);
    let lined = 1.0 - 0.35 * course * (1.0 - smoothstep(0.25, 0.9, hR));
    let briR = (0.45 + 0.55 * smoothstep(0.05, 0.9, hR)) * lined * (0.82 + 0.3 * n1);

    // Ledges: a cap growing upward off each ledge top, uneven along its length.
    let T = pile * px * fallen * keep * (0.5 + 1.0 * n1);
    let o = bake.r * REACH;
    let edge = T * (0.75 + 0.5 * n2);
    // A thin cap starts as a dusting too: specks along the ledge that fill in and brighten
    // with what has fallen. Without it every ledge's whole length lit as a crisp 1 px line
    // the moment T passed half a pixel (the operator saw all ledges pop at once). Built
    // on `fallen` only, so the melt still just thins the cap.
    let thrL = 0.02 + 0.68 * (0.6 * n2 + 0.4 * grain);
    let dust = smoothstep(thrL, thrL + 0.12, fallen * (0.85 + 0.4 * n1));
    let covL = (1.0 - smoothstep(edge - 0.7 * px, edge + 0.7 * px, o)) * step(bake.r, 0.999)
             * smoothstep(0.3 * px, 1.2 * px, T) * dust;
    let briL = (0.68 + 0.32 * smoothstep(0.0, max(edge, px), o))   // brighter toward the top of the pile
             * (0.4 + 0.6 * smoothstep(0.08, 0.85, fallen));

    let gone = 1.0 - smoothstep(0.985, 1.0, ph);   // nothing settled survives the wrap
    let snow = max(covR * briR, covL * briL) * gone;
    let cover = max(covR, covL);
    let deep = max(smoothstep(0.3, 0.8, hR) * covR, covL);

    // Snow catches the projector's light; wet snow turns grey-blue and translucent.
    var col = tint * snow * (0.88 + 0.24 * n2);
    let slush = vec3<f32>(0.42, 0.58, 0.8);
    let wet = smoothstep(0.02, 0.45, ml) * cover;
    col = mix(col, slush * snow * 0.75, wet * 0.7);
    col *= 1.0 + 0.5 * up;   // dark slate returns little: push the blanket

    // Glints: a few crystals twinkle in deep, dry snow.
    let gc = floor(p * 260.0);
    let gh = hash22(gc + vec2<f32>(9.0, 4.0));
    let tws = 0.5 + 0.5 * sin(tw * (1.5 + 3.0 * gh.y) + gh.x * 40.0);
    col += vec3<f32>(1.0) * step(0.982, gh.x) * tws * tws * deep * (1.0 - wet) * 1.1;

    // Drips under the ledges while it melts.
    let melting = sin(3.14159 * min(mp / MELT_SEEN, 1.0));
    if (melting > 0.001) {
        let colw = uv.x * state.resolution.x / 9.0;
        let dh = hash22(vec2<f32>(floor(colw), 7.0));
        let dx = abs(fract(colw) - 0.5);
        let pat = fract(uv.y * 1.3 + dh.y - tw * (0.12 + 0.15 * dh.x));
        let streak = exp(-pat * 40.0) * (1.0 - smoothstep(0.05, 0.14, dx)) * step(dh.x, 0.45);
        col += slush * streak * bake.a * melting * 1.1;
    }

    // ── Falling snow ─────────────────────────────────────────────────────────────
    let dens = storm * snowfall;
    if (dens > 0.0) {
        // Audio never moves a flake: even a bounded audio-driven flutter read as jitter
        // on the wall (the operator's call, 2026-11-05).
        let flutter = 1.0;
        let fs = flake_size;
        var fl = flakes(p, 90.0, 0.05, tw, min(0.38 * dens, 0.95), 1.0, wind * 0.85, flutter, 0.11 * fs, 0.35, sparkle) * 0.55;
        fl += flakes(p, 48.0, 0.075, tw, min(0.30 * dens, 0.95), 2.0, wind * 0.95, flutter, 0.12 * fs, 0.4, sparkle) * 0.8;
        fl += flakes(p, 26.0, 0.11, tw, min(0.22 * dens, 0.95), 3.0, wind, flutter, 0.13 * fs, 0.3, sparkle) * 1.0;
        // The near bokeh layer is out of focus: it never glints.
        fl += flakes(p, 12.0, 0.17, tw, min(0.10 * dens, 0.95), 4.0, wind * 1.1, flutter, 0.12 * fs, 0.0, 0.0) * 0.4;
        col += tint * fl;
    }

    if (sm_amt > 0.0) {
        if (sm_mode == 0u) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == 1u) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = vec3<f32>(1.0) - exp(-col * 1.35 * gain);
    col = dither(col, uv);
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
