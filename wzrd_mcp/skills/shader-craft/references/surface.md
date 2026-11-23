# Reading the wall

What a shader can read of the building it lights, and what each read costs. This is
reference for a piece that wants the wall in it; whether and how it uses the wall is the
piece's own business. Every `wgsl` block with an `fn effect` compiles on the engine, and
each is the smallest call that works, not a look.

- [What the wall can decide](#what-the-wall-can-decide)
- [The reads](#the-reads)
- [The maps](#the-maps)
- [Growth orders](#growth-orders)
- [The surface-map trio's modes](#the-surface-map-trios-modes)
- [Traps](#traps)

Look before you build on a map: `show_info` → `maps` lists the open show's maps with a
line each, and `view_media(["map:<id>"])` shows one. Every show has the photos, the
region distances and the image maps (edges, line art, regions, reflectance). Depth,
normals and depth contours exist only when the show has a depth map, so a piece built on
them keeps a fallback (`depth_bound()`, `conditioning_bound(MAP_X)`).

## What the wall can decide

Some of the things a piece can hand to the building. The list is a starting point, not
the whole space.

| The wall decides | How | Read | In the library |
|---|---|---|---|
| **where** light lands | multiply or threshold the light by a field | `conditioning_field`, `region_inset`, `surface_coverage` | the trio's `Mask` / `Reveal` |
| **which way** it moves | step along the wall's lines | `surface_flow` | `grainLight`, `inkBleed` |
| **when** it arrives | add a field to the phase, so a hit sweeps across the architecture in order | `region_inset`, `surface_depth`, `region_index()`, a growth map | `insetRings`, `depthLadder`, `growthBloom` |
| **how much** | a field sets density, size or threshold locally | any field | the trio's `Drive` |
| **its pieces** | cut the wall into cells along its mortar and edges, once | `fn prepare` over the edge and region maps | `stoneCells` |
| **its relief** | a moving light dotted with the normals | `surface_normal` | `reliefStrobe` |
| **its drawing** | light the wall's own lines, trace them, radiate from them | `MAP_LINEART_XDOG`, `MAP_EDGES_CANNY` | `blueprintScan`, `outlineShatter` |
| **where things grow** | a simulation's rates follow the stone | `surface_albedo` in `update` | `reactionDiffusion` |
| **its picture** | restyle the wall's own photo | a `"default": "surface"` image, `surface_lit` | `surfaceWarp` |

`get_scene_context(scope=["effects"], ids=[…], depth="full")` returns a library effect's
WGSL when you want to see a read used in a working shader.

## The reads

`blur` is a feature size in canvas heights. 0 is one sharp tap. Anything above 0 is a
smooth B-spline at the nearest octave of that size (`1.0 / state.resolution.y` = smooth
at full resolution; sizes snap to octaves, so to sweep a blur on a dial, mix two reads).
A blurred read costs four taps whatever its size, which makes it the cheap way to ask
"what is the wall like around here"; a sharp read costs about half a `sample_image` tap.
Every read is paid per pixel, every frame, so read once and reuse the value.

| Read | Gives |
|---|---|
| `surface_lit(uv, blur)` / `surface_dark(uv, blur)` | the wall under the projector's white / at show time, linear; a blurred read never takes in the sky beside a roofline |
| `surface_albedo(uv, blur)` | where light reads: ~1 lit stone, more on pale stone, ~0 sky, glass, voids, dark slate (it reads `surface_lit` itself) |
| `surface_depth(uv, blur)` | 1 nearest … 0 no surface; 0 everywhere without a depth map (`depth_bound()`). Tuned in show setup: by default relative to the wall's own plane (whole volumes: a bay proud, a wing back), foreground the operator cut is flat wall |
| `surface_relief(uv, blur)` | the wall's fine relief, signed: +1 proud (cornice, sill, lettering), −1 recessed (window reveal, joint), 0 flat wall or off it; normalised per show, 16-bit, so its gradient is a usable slope (raking light, cast shadows). 0 everywhere without one (`relief_bound()`: shows tuned before 2026-11-23) |
| `surface_flow(uv, blur)` | `(dir.xy, coherence, edge)`: the way the wall's lines run; `uv + f.xy * d` moves d canvas heights along them. The sign is arbitrary. Read it with a blur (a single pixel always has a direction) |
| `surface_normal(uv, blur)` | x right, **y up**, z to the viewer; (0,0,1) off the surface or without a depth map |
| `surface_coverage(uv, blur)` | 1 surface, 0 sky and voids; 1 when unknown |
| `wall_weight(uv)` | 0..1, where the wall returns light: pale stone, brick, mud 1; sky, glass, dark slate, foliage 0. About 8 taps; 1 until the wall bundle loads |
| `conditioning(MAP_X, uv, blur)` | a map's stored values; 0 when the show lacks it (`conditioning_bound(MAP_X)`) |
| `conditioning_field(map, uv, blur)` | any map as one 0..1 field (white = the feature; colour-coded maps are folded: edge strength, relief, region grey), for a map picked by a dial |
| `region_sdf(uv)` / `region_inset(uv)` | signed distance to this shape's edge in canvas heights (+ inside) / 0 at the edge → 1 deepest. A merged layer's shape is its whole target |

The per-region identity (`region_bbox()`, `region_centroid()`, `region_index()`,
`region_count()`, `region_seed()`) is in skill `live-engine`: a local frame so a form
fits its shape, an anchor, an order for cascades, a seed to desync copies.

Three reads in use:

```wgsl
// Streaks that run along the wall's lines.
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let flow = surface_flow(uv, 0.03);                 // (dir.xy, coherence, edge)
    let a = state.resolution.x / state.resolution.y;
    var dir = flow.xy * vec2<f32>(a, 1.0);             // into square units
    if (dot(dir, vec2<f32>(0.38, -0.92)) < 0.0) { dir = -dir; }   // a line field has no sign: choose one
    let along = dot(vec2<f32>(uv.x * a, uv.y), dir) - state.time * 0.12;
    let streak = exp(-(1.0 - fract(along / 0.08)) / 0.45);
    let i = streak * smoothstep(0.15, 0.6, flow.z);    // only where the wall has a direction
    return vec4<f32>(vec3<f32>(i), i) * mask;
}
```

```wgsl
// A low light circling the wall: the relief catches it on one side.
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let n = surface_normal(uv, 0.003);                 // y up
    let a = state.time * 0.4;
    let l = normalize(vec3<f32>(cos(a), sin(a), 0.35));
    let i = pow(max(dot(n, l), 0.0), 3.0);
    return vec4<f32>(vec3<f32>(i), i) * mask;
}
```

```wgsl
// A front from the nearest surface to the farthest once a bar, with a fallback.
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    var z = 1.0 - uv.y;                                // no depth map: bottom-up
    if (depth_bound()) { z = surface_depth(uv, 0.004); }
    let i = exp(-abs(z - (1.0 - state.bar_phase)) * 25.0) * surface_coverage(uv, 0.0);
    return vec4<f32>(vec3<f32>(i), i) * mask;
}
```

## The maps

A map's constant is `MAP_` + its id in capitals. `show_info` → `maps` gives each map's
`index`, the value of a `map` dial. Skill `textureflow` has the generator side of the
same maps.

| Map | In a shader (`conditioning(MAP_…, uv, blur)`) |
|---|---|
| `edges_canny` | every visible edge; thin, so read it at blur 0 |
| `edges_direction` | a hue code, not a field: `surface_flow` is the decoded read |
| `lineart_xdog` | the wall's own drawing |
| `surface_soft` | sRGB-encoded broad shapes; `surface_lit(uv, blur)` is the linear read |
| `surface_mask` | read as `surface_coverage` (1 when absent) |
| `surface_reflectance` | how much light each spot returns, smoothed; `surface_albedo` is the live float |
| `surface_pale` | where light reads best, as a picture; `surface_albedo` is the float |
| `regions_color` | one flat colour per region (`region_index()` is the number) |
| `regions_outline` | borders between regions (`region_sdf` is the distance) |
| `regions_distance` | `sqrt(region_inset)`; `region_inset` / `region_sdf` are the floats |
| `depth_normals` | read as `surface_normal` |
| `depth_contours` | equal-depth lines |
| `depth_relief` | the fine relief as a lit plaster cast, a picture; `surface_relief(uv, blur)` is the signed float (+ proud, − recessed) |
| `growth_regions` | arrival time per region, each growing from its deepest point ("Growth orders") |
| `growth_wall` | arrival time over the whole lit wall from a few pale seeds; the default order of `growthBloom` / `growthReveal` |
| `growth_rise` | arrival time climbing from the ground up |
| `growth_show_<n>` | a growth order the show supplies itself (slots 1–8; `show_info` names each); only in shows that filled them |

An `image` input holds the clip, so a map bound there takes the clip's slot: read maps
through `conditioning` instead.

## Growth orders

A growth map holds each pixel's arrival time: white lights first, 255 = first … 1 =
last, **0 = never lit**. Read it at **blur 0** (a blurred read mixes the zeros in at the
edge of the domain and makes it late), decode to `t` in 0..1, and light what has
arrived. The maps are rank-equalised, so the lit area grows at a constant rate. Keep the
front's softness at or above 1/255 of the timeline, or the 8-bit field steps visibly.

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
    let lit = clamp((grown - t) / 0.02, 0.0, 1.0);      // 1 behind the front
    return vec4<f32>(vec3<f32>(lit), lit) * mask;
}
```

**The show's own orders** (`growth_show_<n>`). A show can carry fill orders the operator
picked by eye ("Lines race first", "Regions near→far, centres out"); `show_info` and the
app's map picker list them by name, and they decode the same way
(`conditioning(MAP_GROWTH_SHOW_<n>, uv, 0.0)`, or `growthBloom` / `growthReveal`'s
`field` dial set to the slot's index, 15–22). A show that has them may have dropped the
computed `growth_*` maps: `field`'s default 13 (`growth_wall`) then reads nothing, so
set `field` there.

A growth order cuts the picture it gates into the order's shapes. That suits a piece
built around growth or reveal; over a keyframe + AI-video clip (skill
`projection-story`) it cuts the clip's own motion into unrelated pieces.

Without writing a shader, any library effect grows: set its trio to `map` = a growth
map, mode `Reveal`, and ride `map_amount` from 1 down to 0.

## The surface-map trio's modes

The trio itself (three dials, the contract at `map_amount` 0) is in the skill body. Its
modes share one vocabulary so the operator learns them once. A piece offers the ones
that mean something for it, `Mask` first:

| Mode | What the picked map does |
|---|---|
| **Mask** | light only where the field is white: `out *= mix(1.0, field, amount)` |
| **Reveal** | a threshold the fader rides; the field's dark parts go first: `out *= smoothstep(amount - 0.1, amount, field)` |
| **Warp** | pushes the piece's sampling uv along the field's gradient (one-sided differences: three reads at a blur) |
| **Drive** | sets the piece's own main dial locally (label it with that dial's name: "Density", "Size", "Speed") |
| **Delay** | offsets the piece's phase or time, so motion travels across the field |
| **Tint** | shifts hue or palette |

A mode of the piece's own sits beside them when none of these says it. At `amount` > 0
the trio makes at most three `conditioning_field` reads per pixel and stays off
`region_sdf` and `sample_mask`, which would make it shade the whole canvas. Read at the
displaced uv where the piece displaces, at the output uv otherwise.

## Traps

- **"Is there a wall here" is `surface_coverage`**, not `surface_depth > 0`: a show
  without a depth map reads depth 0 everywhere and the piece goes dark.
- **The wall already dims the light it can't return.** Multiplying your output by
  `surface_albedo` dims it a second time. `wall_weight(uv)` is for moving light toward
  the stone (pulling a glow onto it, seeding growth there), not for gating.
- **`region_sdf` makes the effect shade the whole canvas** (it reads away from the
  pixel, as `sample_mask` does); `region_inset` doesn't. If you read `region_sdf` only
  at the pixel's own `uv` and scale by `mask`, declare `"bounds": "region"` in the
  descriptor, or five canvas-bound regions shade the frame five times.
- **uv.y runs down, normals have y up.** Moving along a normal in uv is
  `uv + vec2(n.x, -n.y) * k`.
- **A map's presence is in `show_info`.** `depth_bound()` and `conditioning_bound(id)`
  exist so the code keeps a fallback, not for probing with test layers.
- **The prelude owns these names**: every read above, `MAP_*`, the wall model's
  `wall_*`, `i_param`. A shader defining one fails to compile.
