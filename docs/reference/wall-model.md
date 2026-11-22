# The wall model: from a render, to projector light, to what the audience sees

Two steps every generated picture goes through. `subtract_background` turns a render of the surface into the light the projector sends. `simulate_projection` predicts how that light looks on the real wall: its materials return different amounts and colours, some of it lands nowhere, and the room adds its own light. Both take a still, a video or a list, so an agent can judge keyframes for free before paying for video, and judge a finished clip without an engine.

## Where the code lives

- `render-core/src/shaders/wall_model.wgsl`: **the physics, its only definition.** Change it here and the Show stage, `--still` and `simulate_projection` all change. Rebuild for the tool to see it (`cargo build --release`; the reply's `notes` say when the binary is older than the shader).
- `render-core/src/wall_model.rs`: `Calibration` (the dials, their defaults and limits), `<show>/wall_model.json`, region gains.
- `render-core/src/simulate.rs` + `shaders/wall_simulate.wgsl`: `render-core --simulate`, the shader over frames from stdin. Its wire format is in the module doc.
- `wzrd/wall_model.py`: everything that isn't physics. Runs the binary (`WZRD_RENDER_CORE`, else the release build), fits photos and masks to the frame, places a clip, writes the report and the comparison sheet.
- `wzrd/subtract.py`: one pipeline for stills and video; `subtract_media` is the entry point.
- `wzrd_mcp/light_tools.py`: both MCP tools, which surface photos and region masks a show offers, saving calibration.

`check_keyframes` is the everyday entry point for keyframes: both steps plus misalignment, in one call. Rejected: re-locking a keyframe (rebuilding it as the surface plus only its added light) before video. Subtraction already does the same, so it changed the projector light by 0.1-0.8 levels out of 255 on 8 keyframes; evidence in [hosted-models.md](hosted-models.md).

## The physics

Per pixel and channel, in linear light, at `amount` 1 (the shader's header has the full account):

    reflected = albedo × sent × projector_gain × projector_white
    seen      = roll_off((albedo × black_level × gain × white + reflected + room) × exposure)

Which photo does which job, and why:

| Photo | Job | Note |
|---|---|---|
| `surface_lit` | albedo | Divided by its mean luminance *under the regions*, so a typical patch returns light 1:1. A whole-frame mean is ruled by a daylit sky (kasbah: 0.24 against 0.08 on the wall). |
| `surface` (dark) | room light | Histogram-processed, not a measurement: the albedo only as a last resort. |
| `surface_ambient` | albedo if there's no lit photo | |

Any one alone works in `--simulate` (`albedo_from` and `room_from` in the reply). With no dark photo, the room is the albedo photo ÷ 20 (kasbah's lit crop is 20–33× its dark one).

## Why the engine owns it

The Design room needs this physics every frame on the GPU, where Python can't run, and Python can call the engine. So there is one WGSL function, and the offline tool is a separate windowless process running it: no app needed, can't stall a running show (it shares the GPU, so it runs under `nice`). Rejected: a Python copy kept in step by a test, which was the first version. A test can pin constants but not a changed formula.

`amount` is the one thing that differs between views, and it is a view setting, not physics: the Design room's surface slider defaults to 0.5 (so does `--still`, `--surface` overrides), the tool always runs at 1.

## The dials

All in `Calibration`, documented there: gain, room level, exposure, albedo cap, projector gamma + white, black level, reflectance contrast, `region_gain`. **No absolute dial has been measured;** defaults are estimates, so reports are for comparing options, not absolutes.

**What one real wall said** (fey, phone video of SurfaceWarp at Wall correction 1, frames SIFT-aligned to the lit photo, each material compared per channel against the pale stone in the same frame, which cancels the phone's exposure and white balance): pale stone against pale stone matched within ~5 %; brick returned ~0.65× what the model predicted in **all three channels** (hue right, only too bright); roof ~0.1×, foliage ~0.35×. So a daylight photo understates how dark the dark materials are, but gets their colour right. Two consequences: `reflectance_contrast` is an exponent on the albedo's **luminance**, not per channel (a per-channel exponent over-saturated brick), and its default is 1.2, nudged toward fey's fit of ~1.4 (roof excluded: it slopes away from the audience, which is geometry, not material). fey keeps its fit as `region_gain` with contrast 1. The stone also read much bluer on camera than predicted; phone white balance and a bluish lamp can't be told apart from video, so fey's `projector_white` takes half of it ([0.79, 0.92, 1]) and the default stays neutral. `projector_white` only changes the prediction: Wall correction ignores it. Set per call (`calibration=`), or per show (`save_calibration=true` → `<show>/wall_model.json`). The engine reads that file when a show opens, so the Design room picks up a saved dial on the next project load or engine restart. The reply's `calibrated` says whether any were saved.

`region_gain` exists for what a photo can't see: glass reads as bright in a daylight photo because it reflects sky, and a glossy roof looks brighter than it returns toward the audience. It is baked into the reflectance photo, so it can darken but not brighten past the photo, and in the Design room it needs a lit photo.

Not a dial yet: lens blur. It needs a neighbourhood of pixels, and this function sees one.

## The inverse: Wall correction

One project-wide master trades the projector's full brightness against the wall's colours: the projector's final pass sends `light / albedo^s` per channel (`wall_compensate` in `wall_model.wgsl`, beside the physics it inverts), `s` the operator's **Wall** fader (0 = off, the default; 1 = full). Pale stone dims, dark and coloured patches are boosted, red brick gets more blue; a pixel pushed past 1 scales all three channels down (hue kept, brightness lost), and where the albedo is ~0 (glass, sky, `region_gain` 0) the light goes out as sent.

- **Where it lives:** `drivers::WallCorrection` (the master, engine-wide like the crossfade master, `master.set {name:"wallCorrection"}`), saved in the show's `session.json` as `wallCorrection`. `final_pass.wgsl` `shade()` applies it after the output masters and before the edge fade and the `overlay.set` image, skipped for every test pattern, so the projector (`fs_main`) and the Design room's wall preview (`fs_preview`) both show it. `--still --wall-correction`, `--simulate`'s manifest `correction`, `WallModel(correction=)`, and the tools' `wall_correction` arg (`simulate_projection`, `view_media(on_wall=True)`, default the show's saved value via `light_tools._saved_wall_correction`).
- **What it divides by:** `wall_model::correction_photo`, the reflectance photo (lit crop, else the dark one; region gains baked in) blurred by `CORRECTION_BLUR` (the effects' `_WALL_BLUR`) in linear light, **weighted by the regions' union**, and stored smaller than the canvas (sampled bilinearly by uv). Engine and `--simulate` both build it there.
- **Why aimed at the neutral wall:** the target is "this light on a perfect neutral wall", what `delta_e` measures against, so the room, gain and exposure cancel and black stays black. Rejected: subtracting the room light to hit an absolute target (it pushes light into dark areas, breaking the additive rule).
- **Why blurred and coverage-weighted:** a sharp albedo 2–3 px off the wall draws a bright ghost of every crack. An unweighted blur mixes the sky into each region's edge: a dark night sky made a bright rim, a daylit sky a dim one.
- **Why `session.json`, not `wall_model.json`:** it is an operator setting, live-tuned like a master, and the engine is that file's only writer, so Python's `_save_calibration` (which rewrites `wall_model.json` whole) can't drop it. Python only reads it.
- **Double correction:** `surfaceWarp`'s (and the in-progress `surfaceFluid`'s) own `compensate` dial divides by the *sharp* lit photo to cancel the wall's fine texture under a warped copy of it. With both up, materials are divided twice. Decision: the effects keep their dial (texture vs material are different jobs); with the Wall fader up, lower `compensate` on those layers.
- **v1 skips** the projector curve (`wall_sent`) and the roll-off; a global headroom mode and a perceptual solve wait for a real wall ([wall-compensation](../TODO/wall-compensation.md)).

Traps:
- **Shader looks are uncorrected light.** `view_media` renders `layer:`/`design` through `--still` in a staged folder without `session.json`, so the stills are the effect's own light and the on-wall step applies the correction once. Staging `session.json` there would correct it twice.
- **Headless runs load the photos lazily** (`Core::load_wall_photos_on_demand`, the first frame the master is above 0): without a preview attached they never load otherwise, and the master would silently do nothing. No photo at all leaves it inert (`GpuContext::wall_correction_inputs` is None).
- `test.py wall_model` pins it: 0 is pixel-identical (tool and engine), 1 drops `delta_e` (both materials to ~0 when the light has headroom), and `--still` agrees with `--simulate` at 0.7 read from `session.json`.

## The report

`efficiency` (returned vs sent), `delta_e` (lit pixels, against the same light on a perfect neutral wall, so it isolates what the wall changes), and per region `light_share`, `returned_share`, `transfer`, `rgb` (per-channel transfer: the wall's tint), `over_room`. Warnings fire on hand-picked thresholds in `wall_model.py` (`LOW_TRANSFER`, `LOSS_WARN`). A video's report samples 16 frames.

## Why subtraction has two modes

`mask` (default) is the look every clip so far has: inside the mask it keeps the render's own pixels, gamma brightened. `additive` sends the difference in linear light: exactly what, added to the wall, makes the render.

- A subtraction in sRGB imprints the wall's texture onto bright subjects and sends about half the light (subject 0.73 → 0.47 on one keyframe), which is why `mask` avoids subtracting there. In linear light a dim wall is tiny next to a bright subject, so `additive` needs no such trick.
- Under a soft glow `mask` also sends some of the wall's own picture back. Measured in linear light on two keyframes, `mask` against `additive`: 16–22 % more light overall, 50–60 % more in the glow, about 7 % more on the subject; ΔE on the wall 1.6 and 0.3 worse. About 70 % of the extra light comes from the 0.85 gamma, which lifts dim values most, and the rest from the wall not being subtracted. Most of the wall texture visible in sent light under a glow is the keyframe's painted spill, in **both** modes: the cast light skill `image-prompting` asks for, not a subtraction fault.
- The default stays `mask` until it has been judged on a real wall: see [wall-compensation](../TODO/wall-compensation.md).

## Why the figure and its cast light are sent apart

Both modes send a keyframe's painted spill as painted: the wall's own texture at near-subject brightness, cut off hard at the mask edge, so on the wall the texture doubles and the subject stops standing out. Separation (step 8 in `wzrd/subtract.py`) sends the **figure** as the mode extracted it, sharp, and the **cast light** as a gain over the wall (render ÷ surface), so the texture divides out; that light is lightly diffused and held under `ambient_ratio` × the figure's own level by a soft knee. `separation` (0–1, default 0.5) blends the cast light between the render's own (0, the raw mode output) and the separated one (1): fully separated loses the detail that matters (shutter slats, fine light around strokes), so the default is the half-way blend, picked by eye on the fey keyframes (Xander asked for a sweet spot between the two). Relative on purpose: a dim, subdued keyframe stays dim (Xander's call; no per-frame normalisation to full range). A video smooths the figure level over time so the cast light can't pump. Both cast lights then fade out at the mask edge instead of stopping there (`spill_fade`, default 0.02 of the short side, a blur sigma): near and past the edge the spill becomes a blurred copy of itself, half strength on the old edge with a soft tail beyond it, the inside untouched. Xander found the hard stop too abrupt; 0.02 picked by eye on the fey keyframes against 0.04, which reads as fog. Not exposed on the MCP tool.

Telling them apart is the fragile part. A pixel is lit wall when its log-luminance detail matches the surface's (local structure similarity); it is figure when it doesn't **and** it stands brighter than the *lit wall* around it, or it is a thin stroke, or blown out. Tried and rejected: morphological top-hat or opening alone (eats broad bodies, colour shift), brightness thresholds (painted stone is as bright as the creature), a guided filter on the light (puts the wall texture back), heavy diffusion (Xander: far too blurry, and stark edges where wall patches were kept as figure). Tuned on the fey keyframes (`projects/fey/sim_keyframes` vs `sim_keyframes2`); sizes scale from a 768-px short side.

The frame rule: the light always comes out in the surface's frame. A render of another size (Pika returns 1344x768 from a 1376x768 keyframe) is mapped in by undoing the model's crop, a still through `align_to_reference`, a video frame by frame through `uncrop_array_to_size` with the bands filled from the colour-corrected surface, so they carry no light. Never a stretch. Rejected: a video keeping its own frame with the surface cropped to it, which left every Pika light clip 32 px narrower than the canvas. `test.py subtract` pins it on a cropped synthetic video.

## Invariants and traps

- **`wall_model.json` keeps the dials under a `"calibration"` key.** A file without it loads as all defaults, with no error or warning. `--still` and `--simulate` read the file from the scene's own folder, so a scratch scene elsewhere gets defaults unless you copy the file next to it.

- **`mask` mode's pixels must not change silently:** clips and the gig's look depend on them. No test pins them: the merge of the old still and video modules was checked once by decoded pixel hash, so compare decoded pixels before and after a change by hand. Separation changed the default output on purpose; `separation=0` is the old pixels.
- **Separation's large blurs (sigma ≥ 4 px) run as shrink → small blur → grow** (`subtract.py::_gauss`, effective sigma matched within ~2 %): the separator step ~1.5× faster, video subtraction only 7–19 % end to end (morphology, components and the encode don't shrink). Accepted by eye on an A/B (Xander: barely a difference); mean |diff| ≈ 0.01 levels, the only change is pixels already on the figure/wall threshold flipping side.
- **Separation's weak spot: lighting events on architecture** (shutters glowing from within). A shutter partly blown out in the keyframe comes out part figure, part capped cast light: mottled near `separation=1`, fine at the 0.5 default. `test.py subtract` pins the rest at full separation: cast light goes out texture-free and under a flat bright subject that stays.
- **Light only lands on regions,** as in the engine. So region masks decide the gate, and glass and sky left out of the regions correctly return nothing. A show with no pack has no gate.
- **The model must stay closed-form and per-pixel,** monotonic in `sent`: that's what makes it invertible for compensation.
- **The engine and the tool must agree:** `test.py wall_model` renders one show through `--still --surface 1` and through `--simulate`, with and without saved dials, and fails if they differ.
- **A show's masks aren't in memory at photo load:** the pack frees `mask_atlas` after the GPU upload, so region gains read the mask files. Indexing the atlas there panics at every show open.
- **Passing a keyframe as light lights the whole building.** `still_has_surface` catches it (real keyframes 8/8, real light 0/8 on the glitch show) and the report warns. It is a warning: a look built from the wall's own picture is legitimate.
- **A daylight "lit" photo bakes in sun and shade.** `_same_lighting` notices when lit and ambient are one lighting and says so in `notes`; it can't notice a daylight lit photo with no ambient beside it.
- **Looking on the wall is `view_media(on_wall=…)`** (files and shaders, through `simulate_frames`; [mcp-server.md](mcp-server.md) "Looking: one tool"); `simulate_projection` is for the file and calibration. `simulate_view` (an older, sRGB-space, luminance-only tool) was removed: everything runs on the engine's physics.
- **After editing `wzrd_mcp/`, restart the hub** (`docs/reference/mcp-server.md`); until then agents still see the old tools.
