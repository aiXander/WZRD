"""MoGe-3 Large on one image -> raw metric depth + valid mask (.npz). Run by `wzrd.depth` only.

A standalone script on purpose: `wzrd.depth` runs it in its own throwaway uv
environment (`uv run --no-project --with <model package> python -I depth_worker.py`),
so the model's heavy dependencies (mlx-vlm / torch + MoGe) never enter WZRD's own
environment, and its ~4 GB of model memory is freed when the process exits.
It imports nothing from `wzrd`.

    python -I depth_worker.py <mlx|torch> <image> <out.npz>

Writes `depth` (float32 H×W, metres, at the image's size) and `mask` (bool H×W,
False where the model sees no surface: sky, voids). Progress goes to stderr.
"""

from __future__ import annotations

import sys
import time

import numpy as np

MLX_MODEL = "mlx-community/moge-3-vitl-mlx-fp32"  # MIT, an MLX port of Ruicheng/moge-3-vitl
TORCH_MODEL = "Ruicheng/moge-3-vitl"


def _say(msg: str) -> None:
    print(f"[depth] {msg}", file=sys.stderr, flush=True)


def run_mlx(image: str) -> tuple[np.ndarray, np.ndarray]:
    from mlx_vlm import load
    from mlx_vlm.models.moge3.generate import MoGe3Predictor, read_image

    _say(f"loading {MLX_MODEL} (first run downloads ~1.5 GB)")
    model, processor = load(MLX_MODEL)
    _say("inferring")
    out = MoGe3Predictor(model, processor).infer(read_image(image), resolution_level=9)
    return np.array(out["depth"], dtype=np.float32), np.array(out["mask"]).astype(bool)


def run_torch(image: str) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from moge.model.v3 import MoGeModel
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _say(f"loading {TORCH_MODEL} on {device} (first run downloads ~1.5 GB)")
    model = MoGeModel.from_pretrained(TORCH_MODEL).to(device).eval()
    rgb = np.asarray(Image.open(image).convert("RGB"), dtype=np.float32) / 255.0
    x = torch.tensor(rgb, device=device).permute(2, 0, 1)
    _say("inferring")
    with torch.no_grad():
        out = model.infer(x, use_fp16=device.type == "cuda")
    return out["depth"].float().cpu().numpy(), out["mask"].cpu().numpy().astype(bool)


def main() -> None:
    backend, image, out = sys.argv[1:4]
    t = time.time()
    depth, mask = (run_mlx if backend == "mlx" else run_torch)(image)
    np.savez_compressed(out, depth=depth, mask=mask)
    _say(f"done in {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
