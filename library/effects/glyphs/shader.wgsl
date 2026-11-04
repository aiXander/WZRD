// glyphs — brightness to characters, and type that lives.
// Library footage effect. Audio: drive `contrast`.
//
// `size` 1–25 sets the glyph dot from 1 to 5 projector pixels (cells 7–35 px);
// 1, 7, 13, 19 and 25 land on whole pixels and are bit-crisp. A cell is a 5×5 glyph plus a one-dot gap on every side, 7 dots across. The grid is
// centred on the clip so sweeping `size` zooms from the middle. 5 taps across each
// cell read the clip. Each projector pixel lights by the exact share of glyph pixels
// it covers, so in-between sizes get clean edges.
//
// Nine sets, sorted by ink where brightness picks: ASCII (74 characters), Blocks,
// Dots, Digits and Classic (the original 9-symbol ramp) pick by brightness; Lines picks - | / \ by edge direction and a small
// ramp elsewhere; Binary, Code (katakana) and Runes (Elder Futhark) are random per
// cell, brightness sets their light. A cell below the first tenth of the tone range
// is empty in every set and motion, so black stays black.
// `equalize` flattens the tone histogram (an empirical CDF from 64 probes over the
// clip), so every ink level gets used; `entropy` spreads the pick over nearby ink
// levels, so flat areas read as varied text instead of one repeated character.
// `shuffle` swaps a share of picks for any glyph; `churn` re-rolls the random choices
// (and `jitter` offsets) so many times per bar, staggered per cell, and a re-rolled
// glyph glints in the accent colour. `motion` adds Rain (falling trails per column),
// Decode (cells scramble then settle each cycle) or Type (cells appear in reading
// order, hold, then erase in the same order).
// Bitmaps are u32s, bit (x + 5 y), drawn as ASCII art and packed by a script.
// Surface (`map`, `map_mode`, `map_amount`): one map read per cell, at its
// centre, only while the fader is up. Mask / Reveal gate whole glyphs; Delay
// puts the map into every clock (churn re-rolls, Rain, Decode, Type) so they
// sweep across the wall in the map's order instead of at random (Type writes
// the map's brightest cells first); Ink picks the glyph by the map's tone
// while the clip still lights it: the wall's own picture written in type.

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

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

// x^c / (x^c + (1-x)^c): contrast that keeps 0 at 0 and 1 at 1. The pre-lift puts
// the pivot at 0.38, not 0.5: footage sits low and would otherwise crush.
fn scurve(x0: f32, c: f32) -> f32 {
    let x = pow(clamp(x0, 0.0, 1.0), 0.72);
    let p = pow(x, c);
    let q = pow(1.0 - x, c);
    return p / max(p + q, 1e-4);
}

// The colour at full brightness, so a dark pixel can still light a line.
fn hue_of(rgb: vec3<f32>) -> vec3<f32> {
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-3);
}

fn hash31(p0: vec3<f32>) -> f32 {
    var p = fract(p0 * vec3<f32>(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
// A per-cell random in [0, 1): `e` an epoch (re-roll counter), `salt` a stream.
fn rnd(cell: vec2<f32>, e: f32, salt: f32) -> f32 {
    return hash31(vec3<f32>(cell, e * 7.13 + salt * 31.7 + layer.region_seed * 101.0));
}
fn rnd_glyph(cell: vec2<f32>, e: f32, salt: f32, n: u32) -> u32 {
    return min(u32(rnd(cell, e, salt) * f32(n)), n - 1u);
}

// Blacks, contrast and the ramp gamma: clip luma (sqrt) to tone in [0, 1].
fn tone(l: f32, blacks: f32, contrast: f32) -> f32 {
    return pow(scurve((l - blacks) / max(1.0 - blacks, 1e-3), contrast), 0.8);
}

fn glyph_count(gset: u32) -> u32 {
    var n = array<u32, 9>(74u, 9u, 9u, 9u, 2u, 26u, 22u, 9u, 9u);
    return n[min(gset, 8u)];
}

// Glyph `i` of set `gset` (0-based; the empty glyph is not stored).
fn glyph_at(gset: u32, i: u32) -> u32 {
    switch gset {
        // Blocks
        case 1u: { var a = array<u32, 9>(4096u, 131200u, 328000u, 17974417u, 22041621u, 22369621u, 28667227u, 33423231u, 33554431u); return a[min(i, 8u)]; }
        // Dots
        case 2u: { var a = array<u32, 9>(4096u, 16777217u, 16781313u, 17825809u, 17829905u, 17843217u, 17847313u, 22037525u, 22041621u); return a[min(i, 8u)]; }
        // Lines: . - | / \ + x o #
        case 3u: { var a = array<u32, 9>(4194304u, 31744u, 4329604u, 1118480u, 17043521u, 4357252u, 18157905u, 15255086u, 11512810u); return a[min(i, 8u)]; }
        // Binary: 1 0
        case 4u: { var a = array<u32, 2>(14815428u, 15255086u); return a[min(i, 1u)]; }
        // Code: アイウエオカキクサシソツテナノハヒホマムメヨラリワン
        case 5u: { var a = array<u32, 26>(2241055u, 4364424u, 6572004u, 32641183u, 9778152u, 10046434u, 5215204u, 6563422u, 6564842u, 3286547u, 6570577u, 6570677u, 2259982u, 2233316u, 3285520u, 18401600u, 31498017u, 4887524u, 8530463u, 32802884u, 1382704u, 33062431u, 6585358u, 4465961u, 6570559u, 7619137u); return a[min(i, 25u)]; }
        // Runes: ᚠᚢᚦᚨᚱᚲᚷᚹᚺᚾᛁᛃᛇᛉᛊᛏᛒᛖᛗᛚᛜᛟ
        case 6u: { var a = array<u32, 22>(2447698u, 18400551u, 2304194u, 19605698u, 19208518u, 8521864u, 18157905u, 2169158u, 18667121u, 4339844u, 4329604u, 4466722u, 6426764u, 4329941u, 4466824u, 4347332u, 6625606u, 18405233u, 18732913u, 2173122u, 4539716u, 18157892u); return a[min(i, 21u)]; }
        // Digits, by ink: 1 7 4 0 2 6 8 9 5
        case 7u: { var a = array<u32, 9>(14815428u, 2167071u, 8682793u, 15255086u, 32584238u, 15252526u, 15252014u, 15235630u, 16268351u); return a[min(i, 8u)]; }
        // Classic (the original 9-symbol ramp)
        case 8u: { var a = array<u32, 9>(4194304u, 131200u, 14336u, 459200u, 4357252u, 18157905u, 11512810u, 22511061u, 33423231u); return a[min(i, 8u)]; }
        // ASCII, by ink: .,':-;!"_|^+<>/\()x~ji[]rvYl?ctfTLJIX=ounkhUCmydbwFOP&HMNZQSG%WegARD@$EB#*
        case 0u, default: { var a = array<u32, 74>(4194304u, 2228224u, 132u, 131200u, 14336u, 2228352u, 4198532u, 330u, 32505856u, 4329604u, 17732u, 145536u, 8521864u, 2236546u, 1118480u, 17043521u, 8523912u, 2232450u, 332096u, 14016u, 6594568u, 14817284u, 6359110u, 12853516u, 1084832u, 4539936u, 4329809u, 14815366u, 4207150u, 14714304u, 12650722u, 2169932u, 4329631u, 32539681u, 6594844u, 14815374u, 18157905u, 1016800u, 15254976u, 23905824u, 18400736u, 18128161u, 18398241u, 15255089u, 31491134u, 22730080u, 15235633u, 32045584u, 16301089u, 11195953u, 1096767u, 15255086u, 1097263u, 23386406u, 18415153u, 18405233u, 18667121u, 32575775u, 23385646u, 16267326u, 15262782u, 27070835u, 18732593u, 14745134u, 15235646u, 18415150u, 18136623u, 16303663u, 15136302u, 16398526u, 32554047u, 16301615u, 11512810u, 22511061u); return a[min(i, 73u)]; }
    }
}

fn bit_at(glyph: u32, g: vec2<f32>) -> f32 {
    if (g.x < 0.0 || g.x >= 5.0 || g.y < 0.0 || g.y >= 5.0) { return 0.0; }
    return f32((glyph >> u32(g.x + 5.0 * g.y)) & 1u);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let gset = u32(clamp(round(f_param(0u)), 0.0, 8.0));
    // `size` 1–25 spans glyph dots of 1–5 projector pixels (cells 7–35 px).
    let cell_px = 7.0 * (1.0 + (max(f_param(1u), 1.0) - 1.0) / 6.0);
    let shuffle = clamp(f_param(2u), 0.0, 1.0);
    let entropy = clamp(f_param(3u), 0.0, 1.0);
    let edges = clamp(f_param(4u), 0.0, 1.0);
    let dot_amt = clamp(f_param(5u), 0.0, 1.0);
    let jitter = clamp(f_param(6u), 0.0, 1.0);
    let churn = max(f_param(7u), 0.0);
    let motion = u32(clamp(round(f_param(8u)), 0.0, 3.0));
    let speed = max(f_param(9u), 0.0);
    let amount = clamp(f_param(10u), 0.0, 1.0);
    let equalize = clamp(f_param(11u), 0.0, 1.0);
    let contrast = max(f_param(12u), 0.2);
    let blacks = f_param(13u);
    let colorize = clamp(f_param(14u), 0.0, 1.0);
    let accent = clamp(f_param(15u), 0.0, 1.0);
    let gain = f_param(16u);
    let map_mode = round(f_param(18u));
    let map_amt = clamp(f_param(19u), 0.0, 1.0);    // `amount` is the motion's own dial

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let origin = round((box_lo() + box_hi()) * 0.5 * res);
    let unit = cell_px / 7.0;
    let q = (floor(uv * res) + vec2<f32>(0.5) - origin) / unit;   // pixel centre, glyph units
    let cell = floor(q / 7.0);
    let centre = (origin + (cell + vec2<f32>(0.5)) * cell_px) / res;
    let d = 0.28 * cell_px / res;
    let c0 = tap(centre).rgb;
    let c_br = tap(centre + d).rgb;
    let c_tl = tap(centre - d).rgb;
    let c_tr = tap(centre + vec2<f32>(d.x, -d.y)).rgb;
    let c_bl = tap(centre + vec2<f32>(-d.x, d.y)).rgb;
    let rgb = (c0 * 2.0 + c_br + c_tl + c_tr + c_bl) / 6.0;
    let l = sqrt(max(dot(rgb, LUMA), 0.0));
    var v = tone(l, blacks, contrast);
    if (v < 0.1) { return vec4<f32>(0.0); }   // dark stays dark, in every set and motion

    // Equalize: replace the tone by its rank among the lit part of the clip (64 fixed
    // probes, soft compare), so the ink levels are used about equally often. Rank is the
    // same in luma as in tone, so probes compare raw luma against the luma where tone
    // reaches 0.1 (inverted in closed form): one tap each, no curve per probe.
    if (equalize > 0.0) {
        let s_min = pow(0.1, 1.25);
        let x_min = 1.0 / (1.0 + pow((1.0 - s_min) / s_min, 1.0 / contrast));
        let l_min = blacks + pow(x_min, 1.0 / 0.72) * (1.0 - blacks);
        var below = 0.0;
        var lit_n = 0.0;
        for (var j = 0; j < 8; j++) {
            for (var i = 0; i < 8; i++) {
                let fi = vec2<f32>(f32(i), f32(j));
                let wob = fract(fi.yx * vec2<f32>(0.618, 0.382)) - vec2<f32>(0.5);   // break the grid
                let pu = mix(box_lo(), box_hi(), (fi + vec2<f32>(0.5) + 0.35 * wob) / 8.0);
                let lp = sqrt(max(dot(tap(pu).rgb, LUMA), 0.0));
                if (lp >= l_min) {
                    lit_n += 1.0;
                    below += smoothstep(-0.04, 0.04, l - lp);
                }
            }
        }
        // Few lit probes make a coarse ranking that lumps cells together: fade it in.
        let trust = smoothstep(2.0, 10.0, lit_n);
        v = mix(v, 0.1 + 0.9 * below / max(lit_n, 1.0), equalize * trust);
    }
    // Surface: one read at the cell's centre while the fader is up.
    var lift = 1.0;     // Mask / Reveal
    var delay = -1.0;   // Delay: the field as a phase (≥ 0 only in Delay)
    var vi = v;         // Ink: the tone the glyph is picked by
    if (map_amt > 0.0) {
        let field = conditioning_field(u32(f_param(17u)), centre, 0.5 * cell_px / res.y);
        if (map_mode < 1.5) {
            lift = select(mix(1.0, field, map_amt), smoothstep(map_amt - 0.1, map_amt, field), map_mode > 0.5);
        } else if (map_mode < 2.5) {
            delay = field;
        } else {
            vi = mix(v, 0.1 + 0.9 * field, map_amt);
        }
    }
    let band = u32(clamp(floor(vi * 10.0), 1.0, 9.0));
    let n = glyph_count(gset);

    // Churn: each cell re-rolls its random choices `churn` times per bar, on its own phase.
    // `churn` and `speed` are integrated in bars (i_param), so riding them never jumps.
    var cphase = i_param(7u) + rnd(cell, 0.0, 9.0);
    if (delay >= 0.0) { cphase = i_param(7u) + mix(rnd(cell, 0.0, 9.0), delay, map_amt); }
    let epoch = floor(cphase);
    let since_s = fract(cphase) / max(churn * state.bpm / 240.0, 1e-4);   // seconds since the re-roll
    var glint = select(0.0, exp(-since_s * 10.0), churn > 0.0);          // glint after a re-roll

    let unordered = gset == 4u || gset == 5u || gset == 6u;
    var idx = 0u;
    if (unordered) {
        idx = rnd_glyph(cell, epoch, 1.0, n);
    } else if (gset == 3u) {
        // Lines: an edge through the cell picks its direction; flat cells a small ramp.
        let lb = sqrt(max(dot(c_br, LUMA), 0.0));
        let lt = sqrt(max(dot(c_tl, LUMA), 0.0));
        let lr = sqrt(max(dot(c_tr, LUMA), 0.0));
        let ll = sqrt(max(dot(c_bl, LUMA), 0.0));
        let g = vec2<f32>((lb + lr) - (lt + ll), (lb + ll) - (lt + lr));   // +x right, +y down
        var ramp = array<u32, 10>(0u, 0u, 0u, 5u, 5u, 6u, 6u, 7u, 8u, 8u);   // . . + + x x o # #
        idx = ramp[band];
        if (edges > 0.0 && length(g) > 0.03 + 0.5 * (1.0 - edges)) {
            let a = abs(g);
            if (a.x > 2.0 * a.y) { idx = 2u; }            // brightness changes across x: '|'
            else if (a.y > 2.0 * a.x) { idx = 1u; }       // across y: '-'
            else if (g.x * g.y > 0.0) { idx = 3u; }       // down-right: '/'
            else { idx = 4u; }                            // '\'
        }
    } else {
        // Brightness picks one of 9 ink levels (not one of n glyphs: 74 fine steps flip
        // on every bit of clip noise); the cell keeps its own glyph within the level, so
        // a big set shows all its characters and stays as calm as a 9-step ramp.
        // `entropy` spreads the level pick up to ±2.25 levels.
        let spread = (rnd(cell, epoch, 13.0) - 0.5) * entropy * 4.5;
        let lv = u32(clamp(floor((vi - 0.1) / 0.9 * 9.0 + spread), 0.0, 8.0));
        let lo = lv * n / 9u;
        let w = max((lv + 1u) * n / 9u - lo, 1u);
        idx = min(lo + min(u32(rnd(cell, epoch, 14.0) * f32(w)), w - 1u), n - 1u);
    }
    if (!unordered && rnd(cell, epoch, 2.0) < shuffle) { idx = rnd_glyph(cell, epoch, 1.0, n); }

    // Ordered sets carry brightness in the glyph's ink; random ones need it in the light.
    var level = select(0.45 + 0.55 * v, 0.15 + 0.85 * v, unordered);
    var lit = 1.0;
    let fast = floor(state.time * 12.0 + rnd(cell, 0.0, 3.0));   // a scramble's own re-roll clock

    let grid_tl = floor(-origin / cell_px);
    let rows = ceil(res.y / cell_px) + 1.0;
    if (motion == 1u) {
        // Rain: two drops per column fall at their own pace; light is their fading trail.
        let col = vec2<f32>(cell.x, -7.0);
        let trail_len = max(amount * rows, 1.0);
        let travel = rows + trail_len;
        var pace = i_param(9u) * (0.6 + 0.8 * rnd(col, 0.0, 4.0));
        if (delay >= 0.0) { pace = pace - delay * map_amt; }    // drops break along the map
        var trail = 0.0;
        var head = 0.0;
        for (var k = 0; k < 2; k++) {
            let h = grid_tl.y + fract(pace + rnd(col, f32(k), 5.0)) * travel;
            let dist = h - cell.y;
            if (dist >= 0.0 && dist < trail_len) {
                trail = max(trail, pow(1.0 - dist / trail_len, 1.3));
                head = max(head, step(dist, 1.0));
            }
        }
        lit = trail;
        if (head > 0.0) { idx = rnd_glyph(cell, fast, 6.0, n); glint = 1.0; }
    } else if (motion == 2u) {
        // Decode: each cycle every cell scrambles, then settles at its own moment. Every
        // cell turning accent at once is a whole-wall flash: at most 2 cycles a second.
        // (above the cap the integral is scaled down: a fast ride there may jump, the cap holds)
        var cyc = i_param(9u) * min(1.0, 480.0 / max(state.bpm, 1.0) / max(speed, 1e-4));
        if (delay >= 0.0) { cyc = cyc - delay * map_amt; }      // cells settle in the map's order
        if (fract(cyc) < amount * rnd(cell, floor(cyc), 7.0)) {
            idx = rnd_glyph(cell, fast, 6.0, n);
            glint = 1.0;
        }
    } else if (motion == 3u) {
        // Type: reading order on, hold (`amount`), then erase in the same order.
        let cols = ceil(res.x / cell_px) + 1.0;
        let n = rows * cols;
        var ord = ((cell.y - grid_tl.y) * cols + (cell.x - grid_tl.x) + 0.5) / n;
        if (delay >= 0.0) { ord = mix(ord, 1.0 - delay, map_amt); }   // the map's brightest first
        let span = 1.0 + 2.0 * amount;
        let h = fract(i_param(9u)) * (1.0 + span);
        let ahead = h - ord;
        lit = select(0.0, 1.0, ahead > 0.0 && ahead < span);
        glint = max(glint, clamp(1.0 - ahead * n / 3.0, 0.0, 1.0) * lit);   // the cursor
    }
    if (lit <= 0.0) { return vec4<f32>(0.0); }

    // Jitter: glyph offset within its gap (± 1 unit) and uneven ink, like a worn typewriter.
    let off = (vec2<f32>(rnd(cell, epoch, 10.0), rnd(cell, epoch, 11.0)) - 0.5) * 2.0 * jitter;
    level *= 1.0 - 0.4 * jitter * rnd(cell, epoch, 12.0);

    let glyph = glyph_at(gset, idx);
    let p = q - cell * 7.0 - vec2<f32>(1.0) - off;   // pixel centre in glyph units
    var on = 0.0;
    if (dot_amt <= 0.0) {
        // Square dots: exact area. The pixel's footprint is at most 1 unit wide (cells
        // are ≥ 7 px), so it overlaps at most 2×2 glyph pixels.
        let hw = 0.5 / unit;
        let a = p - vec2<f32>(hw);
        let i0 = floor(a);
        let w1 = clamp(a + vec2<f32>(2.0 * hw) - (i0 + vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
        let w0 = vec2<f32>(2.0 * hw) - w1;
        on = w0.x * w0.y * bit_at(glyph, i0)
           + w1.x * w0.y * bit_at(glyph, i0 + vec2<f32>(1.0, 0.0))
           + w0.x * w1.y * bit_at(glyph, i0 + vec2<f32>(0.0, 1.0))
           + w1.x * w1.y * bit_at(glyph, i0 + vec2<f32>(1.0, 1.0));
        on = on / (4.0 * hw * hw);
    } else {
        // Round dots (LED board): a rounded square shrinking to a circle, 1 px soft edge.
        let gi = floor(p);
        let f = p - gi - vec2<f32>(0.5);
        let hsz = 0.5 - 0.06 * dot_amt;
        let rr = hsz * dot_amt;
        let sd = length(max(abs(f) - vec2<f32>(hsz - rr), vec2<f32>(0.0))) - rr;
        on = clamp(0.5 - sd * unit, 0.0, 1.0) * bit_at(glyph, gi);
    }
    on *= lit;
    if (on <= 0.0) { return vec4<f32>(0.0); }

    let tint = c_param(0u).rgb;
    let acc = c_param(1u).rgb;
    let base = mix(hue_of(rgb), tint * tint, colorize) * level;
    let colour = mix(base, acc * acc * (0.6 + 0.4 * v), accent * glint);
    if (map_amt > 0.0) { return vec4<f32>(colour * on, on) * (mask * gain * lift); }
    return vec4<f32>(colour * on, on) * (mask * gain);
}
