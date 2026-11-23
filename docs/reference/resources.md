# External resources

A running index of external projects, papers and tools that may be useful for WZRD —
surface extraction, depth/geometry estimation, generative video, projection mapping, realtime GPU work.

**This is a link parking lot, not a dependency list.** Nothing here is used by the codebase
unless a reference doc says so. Append new entries at the top of the relevant section with a
one-or-two-sentence "why we'd care" note — the description should say what it buys *us*, not
just what the project is.

## Shader craft

- [Inigo Quilez's articles](https://iquilezles.org/articles/), [GM Shaders](https://mini.gmshaders.com/), [Hash Functions for GPU Rendering](https://www.jcgt.org/published/0009/03/02/), [Gjøl on banding](https://pixelmager.github.io/linelight/banding).
  *Why we'd care:* the sources behind skill `shader-craft`. Shader agent skills we looked at
  (`web-shaders-agent-kit`, MiniMax `shader-dev`, Shadertoy skills) are catalogues for screens,
  and their display-space habits are wrong for our linear additive output.

## Agent tooling

### Foreman — `~/Documents/GitHub/agent_frameworks/foreman` (local, Xander's own)

Local Bun daemon + browser UI that hosts unmodified Claude Code sessions in its own PTY host and
gives each a visual card (goal, progress, click-to-answer questions, handover) plus a proven
human → agent channel (batched Send, hook / idle-TUI delivery, Pause, Stop) and agent-built HTML
"pages" the human edits directly. Start at its `AGENTS.md`.

*Why we'd care:* it is the agent host the in-app chat should lean on instead of embedding an LLM
or a terminal — direction in [vj-toolbox.md](../TODO/vj-toolbox.md) phase 7. Its tell (a click
that sends one message + context) and click-to-answer question are the two primitives worth
mirroring in WZRD's own UI either way.

## Depth / geometry / surface understanding

### Marigold V2 — <https://github.com/huawei-bayerlab/marigold-v2>

Diffusion-transformer family for dense prediction from a single image: affine-invariant depth
(log/linear/disparity), surface normals, albedo, "see-through" depth (geometry behind glass), and
metric depth completion. Built as LoRA adapters on a frozen Qwen-Image-Edit-2509 backbone, so
fine-tuning to a new dense task is claimed to take <1 week on one consumer GPU. Apache-2.0 (code +
adapters; backbone and datasets keep their own licenses).

*Why we'd care:* the offline toolkit currently reasons about a projection surface in 2D only
(`wzrd/detect.py` colour+Otsu+hull, `wzrd/align.py` homography). Per-pixel depth/normals/albedo of
a real surface photo would give a geometric prior for warping and relighting content to the actual
wall — and the albedo/normal outputs are the missing half of "make projected light sit correctly on
a textured physical surface". Also plausible as a smarter mask/island source than KMeans
(`wzrd/islands.py`).

### Depth Pro 2 (Apple) — <https://github.com/apple-aiml-research/ml-depth-pro-2>

Metric depth from a photo, a video or a live stream with one network (paper arXiv 2611.26603, Nov 2026).
Four sizes (S 24M, B 97M, L 334M, H+ 872M params), PyTorch (CUDA/MPS/CPU, no Triton) and official Core ML
packages (`apple/DepthPro2-coreml`, fixed sizes 640×360…1280×720, a streaming KV-cache state). Sky comes out
as infinite depth (inverse depth 0); no validity mask. **Weights are research-only, non-commercial**
(Apple ML Research Model License); the code is permissive. *In use:* the default still depth map
(`wzrd/depth.py`, size L); live depth from a camera is planned in [../TODO/depth-pro-2.md](../TODO/depth-pro-2.md).

## Stylizing footage with shaders (research behind the Stylize footage effects)

- [Winnemöller, Kyprianidis & Olsen: XDoG](https://users.cs.northwestern.edu/~sco590/winnemoeller-cag2012.pdf): `inkLines`.
- [Winnemöller, Olsen & Gooch: Real-Time Video Abstraction](https://research.adobe.com/publication/real-time-video-abstraction): `toonCel`, and soft quantization's temporal coherence.
- [Acerola's post-processing pipeline](https://github.com/study-game-engines/acerola-post-processing): Kuwahara, DoG and dithering combined; worth reading for the next round.
- [Stefan Gustavson: WebGL halftone tutorial](https://itn-web.it.liu.se/~stegu76/webglshadertutorial/shadertutorial.html): screen angles and antialiasing for `halftone`.
- [Surma: Ditherpunk](https://surma.dev/things/ditherpunk/) and [Rune Skovbo Johansen: Surface-Stable Fractal Dithering](https://runevision.com/tech/dither3d): why screen-fixed dither crawls in motion.
- [Hydra's function list](https://ojack.xyz/hydra-blog/docs/learning/video-synth-basics/): `colorama`, `posterize`, `thresh`; a live-coding VJ's vocabulary (`gradientMap`'s scroll).
- [Elburz: slit-scan in TouchDesigner](https://derivative.ca/community-post/tutorial/slitscan): needs previous frames, so it waits for feedback.

*Why we'd care:* what to borrow when adding the next footage effect, and what the feedback pass unlocks.
