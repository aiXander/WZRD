// matrixRain — a generator: Matrix digital rain, columns of crisp 5×5 glyphs on black whose
// trails run from a bright near-white head (with a soft bloom) down to exactly black, in up to
// four parallax layers that composite additively, the deeper ones smaller, slower and dimmer.
// Adapted from "Better Matrix Rain" by IMIMOT (Shadertoy lsXSDn; the ISF version "heavily
// modified with Claude AI"), no licence stated (Shadertoy's default is CC BY-NC-SA 3.0).
// Ported and reworked for WZRD.
//
// The grid stands still and the heads travel down it cell by cell (the film's look, and crisp
// on a projector: no glyph ever scrolls across a pixel). Each column has its own speed and a
// row of drops spaced one slot apart; each drop its own length. A share of cells flickers to
// new glyphs at `glyph_rate` (an integral, so riding it never re-rolls the wall at once).
// Surface hooks: `depth_layers` (the depth map picks the layer: near surface carries the big
// front rain, far surface the deep rain), `splash` (a head crossing a strong wall edge flares, scrambles
// its glyph, and the trail lingers on the edge: drops wet the architecture). One read each, reused by every layer.
// Audio (`react`): a low kick sends a ring of fresh glyphs out from the region's centre; high
// onsets sparkle glyphs; mid lifts the heads. Ride `speed` for a surge.
// Surface-map trio (f_param 18–20): Mask, Reveal, Warp (the columns bend along the map's
// slope), Drive (the map sets column density: the rain gathers on the feature).

// Kana [0, 26)  Digits [26, 36)  Letters [36, 62)  Kanji [62, 90); bit (x + 5 y), x right, y down.
const GLYPHS = array<u32, 90>(
    2241055u, 4364424u, 6572004u, 32641183u, 9778152u, 10046434u, 5215204u, 6563422u, 6564842u,
    3286547u, 6570577u, 6570677u, 2259982u, 2233316u, 3285520u, 18401600u, 31498017u, 4887524u,
    8530463u, 32802884u, 1382704u, 33062431u, 6585358u, 4465961u, 6570559u, 7619137u, 15324974u,
    14815428u, 32584238u, 16267791u, 9415048u, 16268351u, 15252526u, 2167071u, 15252014u,
    15235630u, 18415150u, 16301615u, 31491134u, 16303663u, 32554047u, 1096767u, 15262782u,
    18415153u, 14815374u, 6594844u, 18128177u, 32539681u, 18405233u, 18667121u, 15255086u,
    1097263u, 23385646u, 18136623u, 16267326u, 4329631u, 15255089u, 4539953u, 18732593u, 18157905u,
    4329809u, 32575775u, 31744u, 1016256u, 32520223u, 4357252u, 33080895u, 33095231u, 33226431u,
    15022414u, 33216164u, 22483940u, 22352740u, 18158261u, 18157700u, 18158564u, 28453860u,
    32651423u, 32668804u, 4357336u, 5232612u, 32641924u, 4337823u, 6444708u, 26556750u, 18536117u,
    26825700u, 15389988u, 26789437u, 22511061u
);

const ROWS_PER_SEC: f32 = 10.0;   // head speed at speed 1, in cells (before per-column spread)
const FLICKER_SHARE: f32 = 0.55;  // cells that flicker at all
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DRIVE: u32 = 3u;

fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
// A cheap 32-bit mix (Wellons' lowbias32) for hashes derived from a pcg2d one.
fn mix32(x0: u32) -> u32 {
    var x = x0;
    x ^= x >> 16u; x *= 0x7FEB352Du;
    x ^= x >> 15u; x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}
fn unit(x: u32) -> f32 { return f32(x >> 8u) * (1.0 / 16777216.0); }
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
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}

// A glyph index for charset `cs` from two randoms.
fn pick_glyph(cs: u32, h: vec2<f32>) -> u32 {
    if (cs == 0u) { return 26u + min(u32(h.x * 36.0), 35u); }       // Latin: digits + letters
    if (cs == 1u) { return min(u32(h.x * 26.0), 25u); }             // Kana
    if (cs == 2u) { return 62u + min(u32(h.x * 28.0), 27u); }       // Kanji
    if (cs == 3u) { return 26u + min(u32(h.x * 2.0), 1u); }         // Binary: 0 1
    // Mix, the film's: mostly kana, then digits, a sprinkle of kanji and letters.
    if (h.y < 0.62) { return min(u32(h.x * 26.0), 25u); }
    if (h.y < 0.86) { return 26u + min(u32(h.x * 10.0), 9u); }
    if (h.y < 0.95) { return 62u + min(u32(h.x * 28.0), 27u); }
    return 36u + min(u32(h.x * 26.0), 25u);
}

// Coverage of one glyph dot along an axis: the dot fills [0.1, 0.9] of its unit, box-filtered
// over a pixel of `px` dot units, so any size reads clean.
fn dot_cov(f: f32, px: f32) -> f32 {
    return clamp(min(f - 0.1, 0.9 - f) / px + 0.5, 0.0, 1.0);
}

fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(18u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let dir = u32(f_param(1u) + 0.5);
    let cell_size = max(f_param(3u), 0.004);
    let n_layers = clamp(i32(f_param(4u) + 0.5), 1, 4);
    let spread = clamp(f_param(5u), 0.0, 1.0);
    let trail_len = max(f_param(6u), 1.0);
    let len_rand = clamp(f_param(7u), 0.0, 1.0);
    let gap = max(f_param(8u), 0.0);
    let density = clamp(f_param(9u), 0.0, 1.0);
    let cs = u32(f_param(10u) + 0.5);
    let head_glow = clamp(f_param(11u), 0.0, 1.0);
    let gain = f_param(12u);
    let palette = u32(f_param(13u) + 0.5);
    let react = clamp(f_param(14u), 0.0, 1.0);
    let canvas_frame = f_param(15u) > 0.5;
    let depth_amt = clamp(f_param(16u), 0.0, 1.0);
    let splash = clamp(f_param(17u), 0.0, 1.0);
    let sm_mode = u32(f_param(19u) + 0.5);
    let sm_amt = clamp(f_param(20u), 0.0, 1.0);

    let res_y = max(state.resolution.y, 1.0);
    let aspect = state.resolution.x / res_y;
    var q = vec2<f32>(uv.x * aspect, uv.y);                  // canvas heights, y down
    let c = region_centroid();
    let qc = vec2<f32>(c.x * aspect, c.y);
    var seed = 0;
    if (!canvas_frame) {
        q -= qc;
        seed = i32(region_seed() * 65536.0);
    }

    // ── The surface-map trio: none of it runs at amount 0 ──
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let e = 0.03;
            let f0 = sm_field(uv, e);
            let fx = sm_field(uv + vec2<f32>(e / max(aspect, 1e-3), 0.0), e);
            let fy = sm_field(uv + vec2<f32>(0.0, e), e);
            q -= vec2<f32>(fx - f0, fy - f0) * (0.25 * sm_amt);
        } else {
            sm_f = sm_field(uv, select(0.004, 0.012, sm_mode == M_DRIVE));
        }
    }
    var dens = density;
    if (sm_amt > 0.0 && sm_mode == M_DRIVE) { dens = mix(density, sm_f, sm_amt); }

    // ── Surface hooks: one read each, shared by every layer ──
    // Depth: a stretched depth (fey's wall sits at 0.43–0.52) as a continuous layer coordinate,
    // 0 = front for the nearest surface, n-1 = the deepest layer for the farthest.
    var depth_on = false;
    var lcoord = 0.0;
    if (depth_amt > 0.0 && depth_bound()) {
        let d = smoothstep(0.2, 0.8, surface_depth(uv, 0.0));
        lcoord = (1.0 - d) * f32(n_layers - 1);
        depth_on = true;
    }
    var edge = 0.0;
    if (splash > 0.0) {
        // The show's Canny edges if it has them, else the wall's own structure tensor.
        var e = 0.0;
        if (conditioning_bound(MAP_EDGES_CANNY)) {
            e = conditioning_field(MAP_EDGES_CANNY, uv, 0.004);
        } else {
            e = surface_flow(uv, 0.004).w;
        }
        edge = smoothstep(0.12, 0.45, e) * splash;
    }

    // ── Rain frame: `a` across the columns, `b` along the fall ──
    var a = q.x; var b = q.y;
    if (dir == 1u) { b = -q.y; }
    else if (dir == 2u) { a = q.y; b = -q.x; }
    else if (dir == 3u) { a = q.y; b = q.x; }

    // Integrated phases, wrapped long (≈ 4.5 h at speed 1) so f32 keeps sub-cell precision.
    let phase = i_param(0u) % 16384.0;
    let gphase = i_param(2u) % 65536.0;
    let tq = state.time % 4096.0;

    // Audio. The kick ring travels from the region's centre (canvas heights).
    let rr = length(vec2<f32>(uv.x * aspect, uv.y) - qc);
    let front = rr - state.beat_phase * 0.9;
    var ring = 0.0;
    let kick = min(state.onset_low, 1.0) * react;
    if (kick > 0.0) { ring = exp(-front * front * 700.0) * kick; }
    let sparkle = min(state.onset_high, 1.0) * react * 0.18;
    let lift = 1.0 + 0.35 * state.audio_mid * react;

    // Colours: trail + head (linear light).
    var hue = 2.55;      // Classic green; Amber, Ice, then Blood (a deeper, more saturated trail)
    var tl = 0.78; var tc = 0.19;
    if (palette == 1u) { hue = 1.15; } else if (palette == 2u) { hue = 3.6; }
    else if (palette == 3u) { hue = 0.5; tl = 0.62; tc = 0.23; }
    var trail_col = oklch(tl, tc, hue);
    var deep_col = oklch(tl - 0.28, tc * 0.8, hue + 0.12);
    var head_col = oklch(0.97, 0.035, hue);
    if (palette == 4u) {
        let t = c_param(0u).rgb; let h = c_param(1u).rgb;
        trail_col = t * t;
        deep_col = trail_col * 0.32;
        head_col = h * h;
    }

    var col = vec3<f32>(0.0);
    for (var li = 0; li < 4; li = li + 1) {
        if (li >= n_layers) { break; }
        let zf = select(0.0, f32(li) / f32(max(n_layers - 1, 1)), n_layers > 1);
        let z = zf * spread;
        let sc = 1.0 / (1.0 + 1.5 * z);                       // back layers: smaller cells
        var w = mix(1.0, 0.3, z);                             // … and dimmer
        if (depth_on) {
            let dl = f32(li) - lcoord;
            w *= mix(1.0, 0.1 + 0.9 * exp(-dl * dl * 1.6), depth_amt);
        }
        let dsz = cell_size * sc / 7.0;                       // one glyph dot, canvas heights
        let px = 1.0 / max(dsz * res_y, 1e-3);                // one pixel, in dots
        let salt = u32(li) * 7919u + 17u;

        // Column (across pitch 7 dots: a 5-dot glyph, a dot of gap either side).
        let aa = a / (7.0 * dsz) + f32(li) * 0.37;
        let colf = floor(aa);
        let fa = aa - colf;
        let ci = i32(colf) + seed;
        let hcu = pcg2d(vec2<u32>(u32(ci) ^ (salt * 0x9E3779B9u), salt));
        let hc = vec2<f32>(hcu) * 2.3283064e-10;            // speed, head offset
        let hcx = mix32(hcu.x ^ hcu.y);
        let col_len = unit(hcx);                              // the column's slot period
        let col_on = unit(mix32(hcx)) < dens;
        if (!col_on && ring < 0.02) { continue; }
        // Rows (along pitch 6 dots).
        let bb = b / (6.0 * dsz);
        let rowf = floor(bb);
        let fb = bb - rowf;
        let ri = i32(rowf);

        // The column's heads: one per slot of `period` cells, all moving at the column's speed
        // (deep layers a little slower per cell too: parallax).
        let speed_k = (0.55 + 0.9 * hc.x) * (0.75 + 0.25 * sc);
        let head = phase * ROWS_PER_SEC * speed_k + hc.y * 977.0;
        let period = max(trail_len * (1.0 + gap) * mix(1.0, 0.65 + 0.7 * col_len, len_rand), 2.0);
        let dq = head - rowf;                                 // cells since the head entered this cell
        let k = floor(dq / period);
        let local = dq - k * period;                          // [0, 1) = the head is in this cell
        let hk = mix32(hcx ^ (u32(i32(k)) * 0x85EBCA6Bu));
        let drop_len = clamp(trail_len * mix(1.0, 0.3 + 1.4 * unit(hk), len_rand), 1.0, period - 0.5);
        let drop_on = col_on && (hk & 1023u) < 922u;          // 90 % of slots carry a drop
        // 1 at the head → 0 at the tail. On a wall edge the trail lingers (`splash`): drops
        // wet the architecture's lines as they pass.
        let wet_len = drop_len * (1.0 + 2.5 * edge);
        var v = 0.0;
        if (drop_on && local < wet_len) {
            v = 1.0 - local / wet_len;
        }

        // Bloom round the lit head cells: this slot's (behind) and the next slot's (ahead),
        // windowed across the column so it fades to 0 before the neighbour's.
        var bloom = 0.0;
        if (head_glow > 0.0 && col_on) {
            let xa = 2.0 * fa - 1.0;
            let win = (1.0 - xa * xa) * (1.0 - xa * xa);
            let da = xa * (3.5 / 6.0);
            let r2 = (0.35 + 0.5 * head_glow) * (0.35 + 0.5 * head_glow);
            let lc = head - k * period;                       // this slot's head, in cells
            let db0 = bb - (floor(lc) + 0.5);
            let db1 = bb - (floor(lc + period) + 0.5);
            if ((hk & 1023u) < 922u && abs(db0) < 2.5) {
                bloom += exp(-(da * da + db0 * db0) / r2);
            }
            if (abs(db1) < 2.5) {
                let hn = mix32(hcx ^ (u32(i32(k) + 1) * 0x85EBCA6Bu));
                if ((hn & 1023u) < 922u) { bloom += exp(-(da * da + db1 * db1) / r2); }
            }
            bloom = max(bloom - 0.05, 0.0) * win * head_glow * 0.75;
        }

        // Upright glyph dot coordinates (x right, y down) inside the cell, whatever the rain's
        // direction: a 5×5 grid in the cell's middle. `ink` is the pixel's dot coverage before
        // the glyph decides which dots are on.
        let ga = fa * 7.0 - 1.0;
        let gb = fb * 6.0 - 0.5;
        var gx = ga; var gy = gb;
        if (dir == 1u) { gy = 5.0 - gb; }
        else if (dir == 2u) { gx = 5.0 - gb; gy = ga; }
        else if (dir == 3u) { gx = gb; gy = ga; }
        var ink = 0.0;
        if (gx >= 0.0 && gx < 5.0 && gy >= 0.0 && gy < 5.0) {
            ink = dot_cov(gx - floor(gx), px) * dot_cov(gy - floor(gy), px);
        }

        // Nothing to draw: no glyph dot here, or a dark cell outside the ring, and no bloom.
        if ((ink <= 0.0 || (v <= 0.0 && ring < 0.02)) && bloom <= 0.0) { continue; }
        // A ring cell: the kick lights it as a fresh head, in every column.
        let cell = pcg2d(vec2<u32>(u32(ci) ^ (salt * 0x9E3779B9u), u32(ri) + salt * 0x85EBCA6Bu));
        let ring_v = ring * select(0.0, 1.0, (cell.x & 1023u) < 410u);   // 40 % of the cells
        let hot = max(v, ring_v);
        if ((hot <= 0.0 || ink <= 0.0) && bloom <= 0.0) { continue; }

        // Head zone: the head cell and the one above burn toward white; a wall edge flares it.
        let hz = select(0.0, 1.0 - smoothstep(0.0, 1.6, local), drop_on && local < drop_len);
        let flare = edge * hz;

        var lit = vec3<f32>(0.0);
        if (hot > 0.0 && ink > 0.0) {
            // The glyph: per-cell random, re-rolled on the cell's own flicker clock; the ring,
            // a flare and a sparkle each scramble it.
            let hf = vec2<f32>(cell) * 2.3283064e-10;
            var epoch = 0u;
            if (hf.x < FLICKER_SHARE) {
                epoch = u32(floor(gphase * (0.5 + hf.y) + hf.x * 17.0));
            }
            let spark = select(0.0, 1.0, unit(mix32(cell.y ^ (u32(tq * 10.0) * 0x27D4EB2Du))) < sparkle);
            if (flare > 0.25 || spark > 0.0 || ring_v > 0.3) { epoch = epoch + 7u + u32(tq * 15.0); }
            let gh = mix32(cell.x ^ cell.y ^ (epoch * 0x2C1B3C6Du));
            let gi = pick_glyph(cs, vec2<f32>(unit(gh), unit(mix32(gh))));
            let g = GLYPHS[gi];
            var ix = u32(gx); let iy = u32(gy);
            if (gi < 26u) { ix = 4u - ix; }                   // the film's kana are mirrored
            if (((g >> (ix + 5u * iy)) & 1u) == 1u) {
                // Trail fades as v² to exactly 0; the head burns toward the head colour.
                let tone = mix(deep_col, trail_col, smoothstep(0.0, 0.8, hot));
                let burn = (hz * (0.9 + 1.4 * head_glow) * lift + ring_v * 1.0 + spark * 0.8) * (1.0 + 2.2 * flare);
                lit = (tone * hot * hot * 1.15 * (1.0 + spark + 1.2 * edge) + head_col * burn) * ink;
            }
        }
        let halo = mix(trail_col, head_col, 0.3 + 0.5 * edge) * bloom * (1.0 + 3.0 * edge);
        col += (lit + halo) * w;
    }

    col = vec3<f32>(1.0) - exp(-col);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
