# Shader cookbook

Tested code for `upsert_effect`: every block here compiles on this engine and was
rendered and looked at. There is no `#import`, so paste the helpers an effect
uses into its own WGSL. Scale, hue and speed constants are starting points: change
them, and turn fixed numbers into dials, so that each new effect is its own.

## Helpers

- `hash22`: cell id → two randoms, the same on every GPU. Pass integer-valued cells.
- `vnoise`, `fbm`: value noise, 0–1. Octaves rotate and detune so peaks don't align.
- `turbulence`: returns a warped position; the cheapest route to liquid.
- `oklch(lightness, chroma, hue_radians)`: linear RGB at even brightness, never negative.
  Chroma above about 0.2 clips into saturated edges.
- `iq_palette`: Inigo Quilez's cosine palette, squared for this linear output.
- `soft_clip`: rolls hot values toward white.
- `dither(col, uv)`: banding fix that leaves black at 0. Apply last, before the mask.
- `out(col, mask)`: masks, and fills in premultiplied alpha.
- `aspect_uv`: uv with square units. `wrap_t(rate, period)`: wrapped time; use a
  multiple of 2π (628.318) for a period when it only feeds `sin`/`cos`, so the wrap
  can't jump.

```wgsl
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
const ROT = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);
fn fbm(p0: vec2<f32>, octaves: i32) -> f32 {
    var p = p0; var a = 0.5; var s = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        s += a * vnoise(p);
        p = ROT * p * 1.01 + vec2<f32>(3.1, 1.7);
        a *= 0.5;
    }
    return s;
}
fn turbulence(p0: vec2<f32>, t: f32) -> vec2<f32> {
    var p = p0; var f = 2.0;
    var r = mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
    for (var i = 0; i < 6; i = i + 1) {
        let phase = f * (r * p).y + t + f32(i);
        p += 0.7 * vec2<f32>(r[0][0], r[1][0]) * sin(phase) / f;
        r = r * mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
        f *= 1.4;
    }
    return p;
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
fn iq_palette(t: f32, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let s = a + b * cos(6.28318 * (c * t + d));
    return max(s * s, vec3<f32>(0.0));
}
fn soft_clip(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) - exp(-c); }
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}
fn out(col: vec3<f32>, mask: f32) -> vec4<f32> {
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
fn aspect_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x * state.resolution.x / max(state.resolution.y, 1.0), uv.y);
}
fn wrap_t(rate: f32, period: f32) -> f32 { return (state.time * rate) % period; }
```

## Looks

Each look is the `effect` function only; add the helpers it calls. Time is GPU ms for
one full 1080p layer on the M2, uncapped (about ×2 at 60 fps).

### liquid-glow

Soft luminous liquid: a turbulence warp read as energy, coloured by the warp itself. The light version of a classic fbm warp; dithered, because it has long dark gradients.

6 turbulence layers + 2 noise; 1.0 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let p = aspect_uv(uv) * 2.5 + 2.0;
    let w = turbulence(p, wrap_t(0.2, 628.318));
    let n = 0.65 * vnoise(w) + 0.35 * vnoise(w * 2.03 + 3.1);
    let e = smoothstep(0.46, 0.85, n);
    let col = oklch(0.5 + 0.4 * e, 0.17 * (1.0 - 0.5 * e), 4.0 + 1.6 * sin(w.x * 0.7) + w.y * 0.2);
    return out(dither(soft_clip(col * e * e * 2.6), uv), mask);
}
```

### filaments

Glowing threads. Read one sine of the warped position as a thin ridge. Raise the exponent for thinner threads.

6 turbulence layers; 0.7 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let p = aspect_uv(uv) * 2.2 + 3.0;
    let w = turbulence(p, wrap_t(0.25, 628.318));
    let v = 0.5 + 0.5 * sin(w.x * 3.0 + w.y * 2.0);
    let filament = pow(1.0 - abs(2.0 * v - 1.0), 6.0);
    let col = oklch(0.8, 0.15, 3.8 + 1.2 * sin(w.y));
    return out(soft_clip(col * filament * 2.2), mask);
}
```

### topographic

Constant-width contour lines, colour stepped per band. The sparsest look here and very readable from a distance.

6 turbulence layers + 2 noise; 0.6 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let w = turbulence(aspect_uv(uv) * 2.0 + 1.0, wrap_t(0.2, 628.318));
    let n = (0.65 * vnoise(w) + 0.35 * vnoise(w * 2.03)) * 14.0;
    let d = 0.5 - abs(fract(n) - 0.5);
    let line = 1.0 - smoothstep(0.0, 1.0, d / max(fwidth(n) * 1.5, 1e-4));
    let band = floor(n);
    return out(oklch(0.8, 0.13, 0.5 + band * 0.35) * line, mask);
}
```

### warp-colour

Domain warp in the classic style, coloured from the warp vector `q`. Use for one hero layer.

8 noise; 1.2 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let p = aspect_uv(uv) * 2.5 + 2.0;
    let t = wrap_t(0.06, 628.318);
    let q = vec2<f32>(fbm(p + vec2<f32>(0.0, t), 2), fbm(p + vec2<f32>(5.2, 1.3) - t, 2));
    let n = fbm(p + 3.5 * q, 4);
    let energy = smoothstep(0.42, 0.85, n);
    let hue = 4.2 + 2.4 * q.x + 1.4 * length(q);
    let col = oklch(0.45 + 0.45 * energy, 0.17 * (1.0 - 0.6 * energy), hue);
    return out(soft_clip(col * energy * energy * 3.0), mask);
}
```

### etched-warp

The same warp read as contour lines with a faint sheen between them.

8 noise; 1.1 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let p = aspect_uv(uv) * 3.0 + 1.0;
    let t = wrap_t(0.06, 628.318);
    let q = vec2<f32>(fbm(p + vec2<f32>(0.0, t), 2), fbm(p + vec2<f32>(5.2, 1.3) - t, 2));
    let n = fbm(p + 3.0 * q, 4) * 8.0;
    let d = 0.5 - abs(fract(n) - 0.5);
    let line = 1.0 - smoothstep(0.0, 1.0, d / max(fwidth(n) * 1.5, 1e-4));
    return out(vec3<f32>(1.0, 0.6, 0.25) * (line + 0.3 * exp(-d * 18.0)), mask);
}
```

### gyroid-lines

A moving slice through a 3D gyroid, bent by turbulence. Morphs rather than scrolls, and costs no noise.

6 turbulence layers + gyroid; 0.6 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let xy = turbulence(aspect_uv(uv) * 3.0, wrap_t(0.1, 628.318)) * 4.0;
    let p = vec3<f32>(xy, wrap_t(0.15, 628.318));
    let g = dot(sin(p), cos(p.yzx));
    let line = 1.0 - smoothstep(0.0, 1.0, abs(g) / max(fwidth(g) * 1.5, 1e-4));
    return out(oklch(0.8, 0.14, 2.4 + 0.3 * xy.x) * (line + 0.25 * exp(-abs(g) * 6.0)), mask);
}
```

### fold-mandala

Fold the space, then draw rings in it: symmetric lace from almost nothing. Note the subtracted floor on the glow. Centre it on `region_centroid()` for a per-region bloom.

4 folds; 0.7 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    var p = (uv - vec2<f32>(0.5)) * vec2<f32>(state.resolution.x / state.resolution.y, 1.0) * 2.0;
    let p0 = p;
    var col = vec3<f32>(0.0);
    let t = wrap_t(0.2, 628.318);
    for (var i = 0; i < 4; i = i + 1) {
        p = fract(p * 1.5) - vec2<f32>(0.5);
        let d = length(p) * exp(-length(p0));
        let ring = abs(sin(d * 8.0 + t)) / 8.0;
        let glow = max(pow(0.012 / max(ring, 1e-3), 1.4) - 0.12, 0.0);
        col += oklch(0.75, 0.14, 0.9 + length(p0) * 1.6 + f32(i) * 0.5 + t * 0.4) * glow;
    }
    return out(soft_clip(col), mask);
}
```

### truchet-weave

Random tile flips make continuous paths. Graphic and geometric; slow noise decides which part of the weave is lit.

1 hash + 2 noise; 0.5 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let p = aspect_uv(uv) * 9.0;
    let cell = floor(p);
    var f = p - cell - vec2<f32>(0.5);
    if (hash22(cell).x > 0.5) { f.x = -f.x; }
    let s = sign(f.x + f.y + 1e-6);
    let d = abs(length(f - vec2<f32>(0.5) * s) - 0.5);
    let line = 1.0 - smoothstep(0.0, 1.0, d / max(fwidth(p.x) * 1.5, 1e-4));
    let breathe = fbm(p * 0.15 + wrap_t(0.05, 628.318), 2) * 2.0;
    let e = smoothstep(0.35, 0.8, breathe);
    return out(oklch(0.82, 0.15, 0.6 + breathe * 2.0) * (line + 0.3 * exp(-d * 14.0)) * e, mask);
}
```

### cells

Voronoi cell edges by true edge distance; points wander. Priciest per pixel here, so keep it to one layer or a small region.

Voronoi 3×3, 2 passes; 1.8 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let x = aspect_uv(uv) * 7.0;
    let n = floor(x); let f = x - n;
    var m = vec2<f32>(0.0); var f1 = 8.0;
    let t = wrap_t(0.5, 628.318);
    for (var j = -1; j <= 1; j = j + 1) { for (var i = -1; i <= 1; i = i + 1) {
        let g = vec2<f32>(f32(i), f32(j));
        let o = 0.5 + 0.5 * sin(t + 6.28318 * hash22(n + g));
        let r = g + o - f;
        let d = dot(r, r);
        if (d < f1) { f1 = d; m = r; }
    } }
    var edge = 8.0;
    for (var j = -1; j <= 1; j = j + 1) { for (var i = -1; i <= 1; i = i + 1) {
        let g = vec2<f32>(f32(i), f32(j));
        let o = 0.5 + 0.5 * sin(t + 6.28318 * hash22(n + g));
        let r = g + o - f;
        if (dot(m - r, m - r) > 1e-5) { edge = min(edge, dot(0.5 * (m + r), normalize(r - m))); }
    } }
    let w = fwidth(x.x);
    let line = 1.0 - smoothstep(0.0, 1.0, edge / max(w * 1.5, 1e-4));
    return out(oklch(0.82, 0.12, 5.0) * (line + 0.2 * exp(-edge * 22.0)), mask);
}
```

### log-polar-web

A grid mapped into log-polar space, spiralling out of the region centroid forever. Thin and cheap.

no noise; 0.3 ms.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let c = (uv - region_centroid()) * vec2<f32>(state.resolution.x / state.resolution.y, 1.0);
    let lp = vec2<f32>(log(length(c) + 1e-3), atan2(c.y, c.x));
    let t = wrap_t(0.15, 628.318);
    let s = vec2<f32>(lp.x * 2.0 - t * 2.0 + lp.y * 1.0 / 3.14159 * 3.0, lp.y * 3.0 / 3.14159 * 3.0);
    let cell = fract(s) - vec2<f32>(0.5);
    let d = max(abs(cell.x), abs(cell.y));
    let w = fwidth(s.x) ;
    let line = 1.0 - smoothstep(0.0, 1.0, abs(d - 0.42) / max(min(w, 0.2) * 1.4, 1e-4));
    let fade = smoothstep(0.02, 0.2, length(c));
    return out(oklch(0.8, 0.15, 3.4 + lp.x) * line * fade, mask);
}
```

### eroded-cloud

Value noise with analytic derivatives, damping detail on steep slopes (`1 / (1 + dot(d, d))`). Gets natural, varied detail with no extra noise calls.

5 noise; 0.8 ms.

```wgsl
fn vnoised(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = hash22(i).x; let b = hash22(i + vec2<f32>(1.0, 0.0)).x;
    let c = hash22(i + vec2<f32>(0.0, 1.0)).x; let e = hash22(i + vec2<f32>(1.0, 1.0)).x;
    let k = a - b - c + e;
    return vec3<f32>(a + (b - a) * u.x + (c - a) * u.y + k * u.x * u.y,
                     du * vec2<f32>(b - a + k * u.y, c - a + k * u.x));
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let t = wrap_t(0.1, 628.318);
    let drift = vec2<f32>(sin(t), cos(t * 0.7)) * 0.4;
    var p = aspect_uv(uv) * 3.0 + 1.5; var d = vec2<f32>(0.0); var a = 0.5; var h = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        let n = vnoised(p);
        d += n.yz;
        h += a * n.x / (1.0 + dot(d, d));
        a *= 0.5;
        p = ROT * p + drift;
    }
    let e = smoothstep(0.22, 0.6, h);
    return out(oklch(0.55 + 0.35 * e, 0.12, 0.9 + 0.8 * h) * e * e * 1.4, mask);
}
```

## Reading the wall

Looks built on the surface reads (skill body, "Reading the surface"). Each uses
`oklch`, `out` and `aspect_uv` from the helpers. The wall decides where the light goes,
so judge them on the show's own pack (`render-core --still`, or `scripts/fx_still.py
--show projects/<show>`), never on a clip.

### edge-lit-inset

A thin rim just inside the shape's edge, a soft glow climbing inward, and a pulse
running in from the edge on each kick. `region_sdf` makes it shade the whole canvas;
use `region_inset` alone for a glow that stays inside.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let d = region_sdf(uv);                       // canvas heights, + inside
    let rim = exp(-abs(d - 0.004) * 900.0);       // a line 0.004 inside the edge
    let glow = (1.0 - region_inset(uv)) * 0.25 * step(0.0, d);
    let pulse = exp(-abs(d - state.beat_phase * 0.08) * 120.0) * state.onset_low;
    let i = clamp(rim + glow + pulse, 0.0, 1.0);
    return out(oklch(0.85, 0.08, 1.2) * i, mask);
}
```

### inset-sweep

Every region drawn as contour rings of its own shape, and a front running from the rim
to the heart once a bar: the wall sets the delay (`Delay` in the surface-map trio's
words). `region_inset` keeps it region-bound, so it costs no canvas shading. Note the
derivative taken before the mask early-out. 0.67 ms for seven regions on `fey`.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let inset = region_inset(uv);                   // 0 at the edge → 1 deepest
    let rings = inset * 10.0;
    let w = max(fwidth(rings), 1e-4);               // derivatives before the early-out
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let d = 0.5 - abs(fract(rings) - 0.5);          // distance to the nearest ring
    let line = 1.0 - smoothstep(0.0, 1.0, d / (w * 1.5));
    let ph = fract(state.bar_phase - 0.8 * inset);  // rim first, heart last
    let front = exp(-ph * 6.0);                     // sharp front, a tail behind it
    let i = line * (0.03 + front * (0.7 + 0.3 * state.onset_low));
    return out(oklch(0.82, 0.12, 0.8 + floor(rings) * 0.3) * i, mask);
}
```

### grain-flow

Streaks travelling along the wall's grain, only on its lines (more edge here than
around), only where it has a direction and returns light. The library's `grainLight`
is this with dials.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let px = 1.0 / state.resolution.y;
    let flow = surface_flow(uv, 0.03);
    let fine = surface_flow(uv, 1.5 * px).w;
    let a = state.resolution.x / state.resolution.y;
    var dir = flow.xy * vec2<f32>(a, 1.0);
    if (dot(dir, vec2<f32>(0.38, -0.92)) < 0.0) { dir = -dir; }   // a line field has no sign
    let p = aspect_uv(uv);
    let lane = floor(dot(p, vec2<f32>(-dir.y, dir.x)) * 18.0);
    let h = fract(sin(lane * 12.9898) * 43758.5453);
    let f = fract((dot(p, dir) - state.time * 0.12 * (0.6 + 0.8 * h)) / (0.05 + 0.1 * h));
    let streak = exp(-(1.0 - f) / 0.45);
    let line = smoothstep(0.0, 0.15, fine - surface_flow(uv, 0.01).w);
    let reads = smoothstep(0.1, 0.7, dot(surface_albedo(uv, 0.004), vec3<f32>(0.2126, 0.7152, 0.0722)));
    let i = streak * line * smoothstep(0.15, 0.6, flow.z) * reads;
    return out(oklch(0.85, 0.07, 1.1) * i, mask);
}
```

### lineart-beat

The wall's own line drawing, lit on the beat and fading over it, where the wall
returns light. Dark (not broken) on a show without the map.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let line = conditioning(MAP_LINEART_XDOG, uv, 0.0).r;
    let env = exp(-state.beat_phase * 4.0);
    let reads = smoothstep(0.1, 0.7, dot(surface_albedo(uv, 0.004), vec3<f32>(0.2126, 0.7152, 0.0722)));
    let i = line * (0.15 + 0.85 * env) * reads;
    return out(oklch(0.9, 0.05, 0.9) * i, mask);
}
```

### depth-reveal

A front sweeps from the nearest surface to the farthest once a bar, lighting the
show's equal-depth lines as it passes. Without a depth map it falls back to a plain
bottom-up sweep (`depth_bound()`).

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    var z = 1.0 - uv.y;
    if (depth_bound()) { z = surface_depth(uv, 0.004); }
    let front = 1.0 - state.bar_phase;            // near (1) to far (0)
    let band = exp(-abs(z - front) * 25.0);
    var lines = 1.0;
    if (conditioning_bound(MAP_DEPTH_CONTOURS)) { lines = conditioning(MAP_DEPTH_CONTOURS, uv, 0.0).r; }
    let i = band * (0.2 + 0.8 * lines) * surface_coverage(uv, 0.0);
    return out(oklch(0.8, 0.12, 4.2 + z) * i, mask);
}
```

### raking-light

A low light orbiting the wall: relief catches it on one side and goes dark on the
other, as at dusk. Normals are y up.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let n = surface_normal(uv, 0.003);
    let a = state.time * 0.4;
    let l = normalize(vec3<f32>(cos(a), sin(a), 0.35));
    let lambert = max(dot(n, l), 0.0);
    let rake = pow(lambert, 3.0) * smoothstep(0.1, 0.7, dot(surface_albedo(uv, 0.004), vec3<f32>(0.2126, 0.7152, 0.0722)));
    return out(oklch(0.82, 0.09, 1.0) * rake, mask);
}
```

### growth-timing

Make any effect **grow** across the wall: the three growth maps (`MAP_GROWTH_WALL`,
`MAP_GROWTH_REGIONS`, `MAP_GROWTH_RISE`) hold each pixel's arrival time, white = lights
first, 255 = first … 1 = last, **0 = never lit**. Read them at **blur 0** (a blurred read
mixes the zeros in at the domain's edge and makes it late), decode to `t` 0..1, and light
what has arrived: `t < grown`. Keep the front's softness **≥ 1/255** of the timeline, or
the 8-bit field steps visibly as it grows. Rank-equalised, so the lit area grows at a
constant rate. The library's `growthBloom` / `growthReveal` are this with play modes.

```wgsl
// 2.0 = never lit (past any `grown`), else 0 = first … 1 = last.
fn growth_t(map: u32, uv: vec2<f32>) -> f32 {
    let r = conditioning_field(map, uv, 0.0);
    if (r < 0.5 / 255.0) { return 2.0; }
    return (1.0 - r) * 255.0 / 254.0;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let t = growth_t(MAP_GROWTH_WALL, uv);
    let grown = fract(state.time / 8.0) * 1.2;          // one fill per 8 s, then a rest
    // (in bars: an integrated dial, `"integrate": {"clock": "bars"}`, as surfaceWarp's `speed`)
    let soft = max(0.02, 1.0 / 255.0);                    // never below 1/255
    let lit = clamp((grown - t) / soft, 0.0, 1.0);        // 1 behind the front
    let front = exp(-pow((grown - t) / 0.03, 2.0)) * step(t, grown + soft);
    let i = lit * 0.35 + front;                           // a bright edge on a dim fill
    return out(oklch(0.85, 0.1, 1.1 + 2.0 * t) * i, mask);
}
```

To make an existing effect grow without writing a shader: set its surface-map trio to
`map` = a growth map, mode **Reveal**, and ride `map_amount` from 1 down to 0.

## A complete effect with dials

The shape to copy: mask early-out, dials read once, per-region desync, a kick that
travels from the region's centre, then soft clip, dither, mask and gain. Uses
`turbulence`, `oklch`, `soft_clip`, `dither`, `out`, `aspect_uv`, `wrap_t`.

```wgsl
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let scale = f_param(0u);
    let hue = f_param(1u);
    let kick = f_param(2u);
    let gain = f_param(3u);

    let p = aspect_uv(uv) * scale + region_seed() * 17.0;
    let w = turbulence(p, wrap_t(0.2, 628.318) + region_seed() * 6.283);
    let v = 0.5 + 0.5 * sin(w.x * 3.0 + w.y * 2.0);
    let filament = pow(1.0 - abs(2.0 * v - 1.0), 14.0);

    // a kick travels out from the region's centre instead of flashing it
    let r = length((uv - region_centroid()) * vec2<f32>(state.resolution.x / state.resolution.y, 1.0));
    let ring = exp(-abs(r - state.beat_phase * 0.7) * 30.0) * state.onset_low * kick;

    let col = oklch(0.78, 0.14, hue + 0.9 * sin(w.y)) * filament * 1.5
            + oklch(0.92, 0.06, hue + 0.4) * ring * 2.0;
    return out(dither(soft_clip(col), uv), mask) * gain;
}
```

```json
{"inputs": [
  {"name": "scale", "type": "float", "default": 2.5, "min": 0.5, "max": 8},
  {"name": "hue", "type": "float", "default": 3.8, "min": 0, "max": 6.283},
  {"name": "kick", "type": "float", "default": 1, "min": 0, "max": 2},
  {"name": "gain", "type": "float", "default": 1, "min": 0, "max": 2}
]}
```

## A clip through a warp

An effect with an `image` input (add `{"name": "image", "type": "image"}` to its
inputs). The displaced read clamps into the clip's box and `mask` stays at the output
uv. Two float dials: amount and gain. Uses `turbulence`, `aspect_uv`, `wrap_t`.

```wgsl
fn clamp_box(uv: vec2<f32>) -> vec2<f32> {
    let b = layer.image_box;
    return clamp(uv, b.xy, b.zw);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let amount = f_param(0u) * 0.02;
    let w = turbulence(aspect_uv(uv) * 3.0, wrap_t(0.2, 628.318)) - aspect_uv(uv) * 3.0;
    let c = sample_image(clamp_box(uv + w * amount));
    return c * mask * f_param(1u);
}
```

## Small pieces

Band-limit an octave (fade it before it aliases, and skip the call once it's gone):

```wgsl
fn fbm_limited(p0: vec2<f32>, w: f32) -> f32 {
    var p = p0; var a = 0.5; var s = 0.0; var f = 1.0;
    for (var i = 0; i < 5; i = i + 1) {
        let fade = 1.0 - smoothstep(0.25, 0.5, w * f);
        if (fade <= 0.0) { break; }
        s += a * fade * vnoise(p);
        p = ROT * p * 1.01 + vec2<f32>(3.1, 1.7);
        a *= 0.5; f *= 2.02;
    }
    return s;
}
```

Call it as `fbm_limited(p, fwidth(p.x))`, taking `fwidth` before any branch.

Envelopes (x from 0, peak or decay shaped; Inigo Quilez):

```wgsl
fn exp_impulse(x: f32, k: f32) -> f32 { let h = k * x; return h * exp(1.0 - h); }
fn cubic_pulse(c: f32, w: f32, x0: f32) -> f32 {
    let x = abs(x0 - c);
    if (x > w) { return 0.0; }
    let u = x / w;
    return 1.0 - u * u * (3.0 - 2.0 * u);
}
fn parabola(x: f32, k: f32) -> f32 { return pow(4.0 * x * (1.0 - x), k); }
```

Local frame of a region, so a form fits its shape:

```wgsl
fn region_uv(uv: vec2<f32>) -> vec2<f32> {
    let b = region_bbox();
    return (uv - b.xy) / max(b.zw - b.xy, vec2<f32>(1e-4));
}
```

Noise with analytic derivatives is in `eroded-cloud` (`vnoised`): it returns value and
gradient for the price of one call, compared with three for finite differences. Useful
for fake lighting or flow along a field.

## Sources

Inigo Quilez: [domain warping](https://iquilezles.org/articles/warp/),
[fBM](https://iquilezles.org/articles/fbm/), [palettes](https://iquilezles.org/articles/palettes/),
[remapping functions](https://iquilezles.org/articles/functions/),
[noise derivatives](https://iquilezles.org/articles/morenoise/).
Xor / GM Shaders: [turbulence, dot noise, tanh tonemap](https://mini.gmshaders.com/).
Kishimisu: [shader art coding](https://www.youtube.com/watch?v=f4s1h2YETNY) (the fold).
Jarzynski & Olano: [Hash Functions for GPU Rendering](https://www.jcgt.org/published/0009/03/02/) (`pcg2d`).
Jimenez's interleaved gradient noise, via [Wronski](https://bartwronski.com/2016/10/30/dithering-part-three-real-world-2d-quantization-dithering/).
Gjøl: [removing banding](https://pixelmager.github.io/linelight/banding).
Björn Ottosson: [Oklab](https://bottosson.github.io/posts/oklab/).
