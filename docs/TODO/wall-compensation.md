# Wall model: correcting light for the wall, then measuring it

The forward model is built: [reference/wall-model.md](../reference/wall-model.md). This plan is what comes after: v1 compensation shipped (section 1, open follow-ups listed there); calibration from photos (section 3) is unscheduled.

## Open now

- **Judge `additive` vs `mask` subtraction on a real wall,** then decide the default. Same clip, both modes, on the projector.
- **Simulation vs a real wall: first pass done on fey** (relative, per material; result in [reference/wall-model.md](../reference/wall-model.md) "The dials"). Open: whether fey's stone really reads cold blue (bluish lamp) or that was the phone (half of it went into fey's `projector_white`); absolute dials still need section 3.
- **Judge v1 on a real wall:** Xander saw Wall correction 1 noticeably help on fey (by eye, no A/B shots). Still wanted: one clip at 0 and 1, photographed from the audience, now with fey's region gains saved. Venue-only; goes in the gig-day checks, not the AFK runbook.
- **Room light at night (fey, one frame):** unlit stone ≈ 3–8 % of projected white, which is the preview's dark ↔ lit at ~0.6. If that holds on other walls, Design could default to it instead of 1 (lit).

## 1. v1 compensation: one project-wide slider (shipped)

The **Wall** fader (Masters panel) divides the projector's light by the wall's blurred albedo^strength in the final pass, live and per show. Done — see [reference/wall-model.md](../reference/wall-model.md) "The inverse: Wall correction".

**Later, once v1 has been on a wall:** a global headroom scale as a second mode if per-pixel clipping leaves visible holes; solving in a perceptual space (ΔE) rather than per channel; inverting the projector gamma (`wall_sent`) and the highlight roll-off (`wall_shoulder`), which v1 skips because the default gamma is "no curve" and the roll-off only bites near full output.

## 2. Why a closed-form inverse is possible

The forward model is per pixel, closed form and monotonic in `sent` (an invariant in [reference/wall-model.md](../reference/wall-model.md)), so every refinement above stays a few shader lines. A neighbourhood term (lens blur, section 3) would break that and needs its own pass.

## 3. Calibration from photos (needs the agent to have a camera)

Project known patterns, photograph them from the audience's position, fit `Calibration`, save to `<show>/wall_model.json`. Each dial maps to a pattern:

| Pattern | Measures |
|---|---|
| Black, projector on vs off | `black_level`, and the room term per pixel: replaces the dark photo's guess |
| White, then a grey ramp | a real per-pixel albedo (`white − black`), `projector_gamma` |
| Red, green, blue | `projector_white`, and channel crosstalk: this needs a 3×3 per-pixel transfer instead of today's diagonal one |
| A fine grid | lens blur, which isn't a dial yet: it needs a neighbourhood of pixels, so a spatial pass ahead of `wall_model.wgsl` |

Alignment: SIFT matched phone frames to the lit photo only when the projection showed the wall's own picture (SurfaceWarp); dots, rain and a dark creature frame left too little architecture. Start every pattern set with the lit photo projected for a few seconds, from a fixed phone position, so one homography covers the set.

Camera traps: lock exposure and white balance across the set, and shoot raw or linearise, or phone tone mapping becomes albedo. `reflectance_contrast` only exists to undo that compression when a photo is all we have; a measured albedo should retire it, and makes v1's correction strength honest.

A camera tool exists but is off (`capture_camera_snapshot`, `local_tools.py`). Patterns would go through `overlay.set` or a test scene, on the design leg only unless the operator says otherwise. Promotion to the wall stays the operator's.
