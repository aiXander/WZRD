# Depth Pro 2 — live depth from a camera (the still depth map shipped)

> **Status:** the still map is built (below). **Live depth is a design, not started:** Xander will ask for it
> when a camera input is on the table. Decided with Xander 2026-11-23: the research-only licence is fine for his
> own shows "for now"; the live machine is **this base M2** (10-core GPU, 24 GB); camera hardware is undecided
> (recommendation in §3).
> Model facts: [../reference/resources.md](../reference/resources.md) "Depth Pro 2". How the still map works:
> [../reference/mcp-server.md](../reference/mcp-server.md) "Depth map".

## Shipped: the still depth map

`wzrd/depth.py` backend `depthpro2` (default; size L, PyTorch MPS/CUDA, bf16, at the crop's size) beside MoGe-3
(`moge3-mlx`, `moge3-torch`). Same `depth.png` contract, so nothing downstream changed. ~8 s per crop on the
M2, weights in the torch hub cache (H+ was tried: same maps, twice the time). Sky = farther than `DEPTHPRO2_SKY_M` (no validity output). Compared on
fey, pannenhuis and stadsmakers (`test_results/depth_test/depthpro2/`): as good or sharper everywhere (flip viewer: `index.html` there). Existing
shows keep their MoGe maps until a crop is locked in again. The model's map is then tuned to the wall (range cut, tilt out, a relief map): mcp-server.md "Depth tuning". A product or public release switches the default
back to MoGe-3 (`commercial-readiness.md`, CM4).

## 1. What live depth would be

```
camera ──► producer (separate process or app thread)          render-core (portable, no model code)
           Depth Pro 2 S, Core ML streaming package ──frames──► live input "cam": rgb + depth textures
           (Linux later: PyTorch / TensorRT)                    image: { live: "cam.depth" }
                                                                WGSL: threshold vs depth plate → mask
```

- **The engine stays model-agnostic.** It gains one generic source, a *live input*: named textures an outside
  producer replaces every frame (`cam` RGB, `cam.depth` R16F inverse depth, later `cam.mask`). A layer reads it
  like a clip or feed (`image: { live: "cam.depth" }`); a prelude helper `live_depth(uv)` gives shaders the
  camera's depth in canvas space. Producers swap without touching the engine: Depth Pro 2, Apple Vision person
  segmentation, a hardware depth camera. Rule 1 (`render-core` portable) holds; the Mac capture + Core ML
  producer lives in `wzrd-app/src-tauri` or a small Swift helper. Apple's repo ships a working Swift camera →
  Core ML depth demo (`demo/apple/` in ml-depth-pro-2) to start from.
- **Unbuffered streaming**: each frame is predicted on arrival (no lookahead) and attends the previous 3
  through Core ML state (`makeState()`, the published `*_w4` packages). That is what keeps it steady (the
  paper's jitter is 8–10× lower than Depth Pro v1). Buffered mode adds a 16-frame delay: never live.
- **Fix the focal length** from a one-time calibration instead of the per-stream estimate, so the metric scale
  doesn't drift during a set. The Core ML package outputs inverse depth only; metres = `f_px / (W · inv)`.

## 2. Measured on this M2 (2026-11-23)

Apple's published `apple/DepthPro2-coreml` package, size S, 4-frame window, median ms per frame, idle machine
(`coremltools` 9.0, script kept in the session only; rerun = load the package with `function_name="res_WxH"`,
`make_state()`, time `predict`):

| S | 640×360 | 854×480 |
| --- | --- | --- |
| GPU | 60 ms (17 fps) | 139 ms (7 fps) |
| "ANE" (`CPU_AND_NE`) | 63 ms (16 fps) | 202 ms (5 fps) |

- **Only S at ≤ 640×360 is live-capable on this machine**, at ~15–17 fps. B and up are out.
- **The Neural Engine doesn't help with Apple's packages**: they're exported for the GPU, and with the ANE
  selected it runs no faster, so most of the work likely lands elsewhere (Core ML's compute plan reports
  nothing for this stateful package, so where each op runs is unverified).
- **Not measured yet: the cost to the wall.** On the GPU this inference shares the M2 with the 60 Hz render.

**Before building, gate G2:** (a) export S at 512×288 (`python -m demo.export stream -m depthpro2-s -w 4
-s 288x512`) and time it; (b) run it under the perf gate's busiest scenario and see what the wall loses. If the
wall drops frames, the options are an ANE-targeted export (attention ops rewritten for the ANE, Apple's
`ml-ane-transformers` approach), a lower rate (depth at 10 fps, upsampled and held), or a producer that costs
no GPU (§3).

## 3. Camera and producer: recommendation

Three routes, in the order to try them:

1. **A USB webcam with manual exposure, mounted right beside the projector lens** (e.g. a Logitech Brio-class
   camera). Cheapest way to prove the whole chain with Depth Pro 2 S. Its weakness: the camera also sees the
   projection, and light landing on a performer changes the picture the model reads (a feedback loop when the
   mask lights the performer).
2. **The same camera seeing infrared instead**: an IR-sensitive camera (IR-cut filter removed) + an 850 nm
   floodlight + an IR-pass filter. Projectors emit little IR, so the camera stops seeing the show. Open
   question: how well Depth Pro 2 reads a grey IR image; test before buying more.
3. **A stereo depth camera with its own IR projector** (e.g. Luxonis OAK-D Pro, Orbbec Gemini class). True
   metric depth, blind to the projection, computed on the camera, **zero GPU and ANE cost on the M2**. Coarser
   edges than Depth Pro 2, a limited range (a few metres to ~10 m), and a vendor SDK. **For "mask whoever is on
   stage" on a base M2 this is the most robust option**, and the live-input contract takes it unchanged.

Also free, for people only: Apple Vision person segmentation (built into macOS, runs on the ANE), as a
`cam.mask` producer next to depth.

## 4. From depth to a mask that follows a performer

- **Depth background plate.** At soundcheck, record the empty stage's depth (median of a few seconds). Mask =
  "nearer than the plate by more than *margin*". Works on slanted walls and uneven floors, and leftover scale
  drift cancels. A plain "nearer than 3 m" stays available as a dial.
- **Threshold in the shader**, as an ordinary effect with dials (margin, feather, dilate, hold), so a mask is
  just another layer input every effect can use.
- **Camera → canvas registration**: a homography from 4+ wall points (the alignment pins' UI pattern). A body
  in front of the wall lands off by `baseline × (1 − z_body / z_wall)`: a camera 20 cm from the lens, a
  performer 6 m out against a wall at 8 m, gives 5 cm; a camera 1 m away gives 25 cm. Mount it at the lens.
- **Latency**: camera (~35–50 ms) + inference (~60 ms) + engine (~17 ms) + projector (~20–50 ms) ≈
  130–180 ms. A walking performer (1.4 m/s) moves ~20–25 cm meanwhile, so the mask trails. Dilate and feather
  it: good for glows, auras, silhouettes; not tight edges.
- **Gate G3** (screen-bound, on the real wall → AFK runbook block when built): the projection-pollution
  feedback loop and the registration error on a real body.

## 5. Work packages (live)

| # | What | Needs | Gate |
| --- | --- | --- | --- |
| DP3 | Export S at 512×288; time it; run it under the perf gate's load and report the wall's loss | nothing (free) | G2 |
| DP4 | `render-core` live input (named textures replaced per frame, `image: { live: … }`, `live_depth(uv)`) + a perf scenario; a file-replay producer first, so it tests without a camera | Xander asks for live + G2 | perf gate |
| DP5 | Mac producer: AVFoundation capture + Core ML stream (from Apple's Swift demo) in `wzrd-app`; camera registration; depth plate; a threshold-mask effect | DP4 + a camera (§3) | G3 |

Open for Xander when live comes up: which camera route (§3), and whether the next gig needs it at all.
