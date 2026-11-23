"""One depth model on one image -> raw metric depth + valid mask (.npz). Run by `wzrd.depth` only.

A standalone script on purpose: `wzrd.depth` runs it in its own throwaway uv
environment (`uv run --no-project --with <model package> python -I depth_worker.py`),
so the model's heavy dependencies (torch, mlx-vlm, the model packages) never enter
WZRD's own environment, and its model memory is freed when the process exits.
It imports nothing from `wzrd`.

    python -I depth_worker.py <depthpro2|moge3-mlx|moge3-torch> <image> <out.npz>

Writes `depth` (float32 H×W, metres, at the image's size) and `mask` (bool H×W,
False where there is no surface: sky, voids). Progress goes to stderr.
"""

from __future__ import annotations

import sys
import time

import numpy as np

DEPTHPRO2_MODEL = "depthpro2-l"  # Apple ML Research Model License (research use only); the code is permissive
#: Depth Pro 2 has no validity output: sky comes back infinite (the larger sizes) or a few
#: km away (smaller ones). Anything farther than this is no surface the projector can reach.
DEPTHPRO2_SKY_M = 1000.0
MLX_MODEL = "mlx-community/moge-3-vitl-mlx-fp32"  # MIT, an MLX port of Ruicheng/moge-3-vitl
TORCH_MODEL = "Ruicheng/moge-3-vitl"


def _say(msg: str) -> None:
    print(f"[depth] {msg}", file=sys.stderr, flush=True)


def _read_rgb(image: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(image).convert("RGB"))


def run_depthpro2(image: str) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from depth_pro_2 import create_model_and_transforms

    # The package picks CUDA, then MPS, then the CPU, in bf16 on a GPU (as trained).
    _say(f"loading {DEPTHPRO2_MODEL} (first run downloads ~1.4 GB to the torch hub cache)")
    model, transform = create_model_and_transforms(DEPTHPRO2_MODEL)
    _say("inferring")
    # No f_px: the crop is rectified, so its EXIF focal length (if any) no longer holds;
    # the built-in FOV estimator only sets the metres, and the map is normalised anyway.
    out = model.infer(transform(_read_rgb(image)))
    depth = out["depth"].float().cpu().numpy()
    if torch.backends.mps.is_available():
        _say(f"MPS peak driver memory {torch.mps.driver_allocated_memory() / 2**30:.1f} GB")
    with np.errstate(invalid="ignore"):
        mask = np.isfinite(depth) & (depth > 0) & (depth < DEPTHPRO2_SKY_M)
    return depth, mask


def run_moge3_mlx(image: str) -> tuple[np.ndarray, np.ndarray]:
    from mlx_vlm import load
    from mlx_vlm.models.moge3.generate import MoGe3Predictor, read_image

    _say(f"loading {MLX_MODEL} (first run downloads ~1.5 GB)")
    model, processor = load(MLX_MODEL)
    _say("inferring")
    out = MoGe3Predictor(model, processor).infer(read_image(image), resolution_level=9)
    return np.array(out["depth"], dtype=np.float32), np.array(out["mask"]).astype(bool)


def run_moge3_torch(image: str) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from moge.model.v3 import MoGeModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _say(f"loading {TORCH_MODEL} on {device} (first run downloads ~1.5 GB)")
    model = MoGeModel.from_pretrained(TORCH_MODEL).to(device).eval()
    x = torch.tensor(_read_rgb(image).astype(np.float32) / 255.0, device=device).permute(2, 0, 1)
    _say("inferring")
    with torch.no_grad():
        out = model.infer(x, use_fp16=device.type == "cuda")
    return out["depth"].float().cpu().numpy(), out["mask"].cpu().numpy().astype(bool)


RUNNERS = {"depthpro2": run_depthpro2, "moge3-mlx": run_moge3_mlx, "moge3-torch": run_moge3_torch}


def main() -> None:
    backend, image, out = sys.argv[1:4]
    t = time.time()
    depth, mask = RUNNERS[backend](image)
    np.savez_compressed(out, depth=depth, mask=mask)
    _say(f"done in {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
