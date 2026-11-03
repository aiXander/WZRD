# Wall model: measuring it, then correcting light for the wall

The forward model is built: [reference/wall-model.md](../reference/wall-model.md). This plan is what comes after. Not started. Nothing here is scheduled.

## Open now

- **Judge `additive` vs `mask` subtraction on a real wall,** then decide the default. Same clip, both modes, on the projector.
- **Compare a simulation to a photo of the wall** on the first real show. Nothing has been compared with reality yet, only with the engine's preview.

## 1. Calibration from photos (needs the agent to have a camera)

Project known patterns, photograph them from the audience's position, fit `Calibration`, save to `<show>/wall_model.json`. Each dial maps to a pattern:

| Pattern | Measures |
|---|---|
| Black, projector on vs off | `black_level`, and the room term per pixel: replaces the dark photo's guess |
| White, then a grey ramp | a real per-pixel albedo (`white − black`), `projector_gamma` |
| Red, green, blue | `projector_white`, and channel crosstalk: this needs a 3×3 per-pixel transfer instead of today's diagonal one |
| A fine grid | lens blur, which isn't a dial yet: it needs a neighbourhood of pixels, so a spatial pass ahead of `wall_model.wgsl` |

Camera traps: lock exposure and white balance across the set, and shoot raw or linearise, or phone tone mapping becomes albedo. `reflectance_contrast` only exists to undo that compression when a photo is all we have; a measured albedo should retire it.

A camera tool exists but is off (`capture_camera_snapshot`, `local_tools.py`). Patterns would go through `overlay.set` or a test scene, on the design leg only unless the operator says otherwise. Promotion to the wall stays the operator's.

## 2. Compensation (the final goal)

Solve for the signal that lands closest to the intended picture. The model inverts per pixel:

    sent = (target / exposure − room) / (albedo × gain × white) − black_level, clipped to 0..1

So less light on pale stone, more on dark or coloured patches. The hard part is what the clip does: a dark slate roof can't reach the target, and neither can a blue target on red brick, so naively filling the gap burns the projector's range and leaves visible holes. Candidates: scale the whole picture to what the worst region can reach (dimmer overall, even), per-region limits, or accepting loss where it's small. Solve in a perceptual space (the report's ΔE) rather than per channel, keeping hue over brightness.

Where it runs decides the cost:

- Offline in `subtract_background`, as a third mode: simple, baked per show into each clip.
- In the engine, solving `wall_model.wgsl` backwards in the projector's `final_pass`: works on every effect and clip, live, at one extra photo read, but touches the perf-gated path. `surfaceWarp`'s `compensate` dial is the existing precedent for dividing by the wall (`docs/reference/effects-library.md`).

The measure is ready: `delta_e` should drop, and `simulate_projection` can check a compensated clip before it goes near a wall.
