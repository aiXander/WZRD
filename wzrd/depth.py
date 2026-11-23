"""
Depth map of a surface photo: one image in, one canvas-sized 16-bit grey PNG out.
Show setup runs it once per show on the locked crop; the engine reads it as
`sample_depth(uv)` (Parallax is its first user).

The PNG holds **inverse depth, near = bright**, normalised per image: the valid
surface spans [VALID_FLOOR, 1] (its own 1st..99th percentile, so a few stray
pixels don't flatten the rest) and 0 means no surface (sky, voids). Relative, not
metric: the metres it was made from go in the result dict.

Backends (`SPECS`), one model each:
- `depthpro2` (the default): Apple's Depth Pro 2, size L, PyTorch on MPS (Apple
  Silicon) or CUDA, bf16, at the crop's own resolution. It has no validity mask, so
  the worker calls anything past `DEPTHPRO2_SKY_M` sky. **Its weights are licensed
  for research use only** (Apple ML Research Model License); a product or a public
  release would switch the default back to MoGe-3 (docs/TODO/depth-pro-2.md).
  ~8 s per crop on an M2, model load included.
- `moge3-mlx` (macOS on Apple Silicon) / `moge3-torch` (Linux, NVIDIA, needs
  Triton): Microsoft's MoGe-3 Large, MIT, with its own validity mask. ~11 s on an M2.

The model runs in a throwaway uv environment (`depth_worker.py`, `uv run
--no-project --with ...`): its dependencies (mlx-vlm pins an OpenCV this repo
can't take; torch is gigabytes) stay out of WZRD's environment, and its memory is
freed when the call ends. The first call per machine downloads the packages and
the weights (minutes; Depth Pro 2 L is ~1.4 GB, in the torch hub cache); later
calls start in seconds from uv's and the model caches.

Usage:
    python -m wzrd.depth surface_lit.png -o surface_depth.png [--backend depthpro2|moge3-mlx|moge3-torch]
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np

PathLike = Union[str, Path]

#: The model package per backend, pinned: the worker's environment is built from these.
SPECS = {
    "depthpro2": ["depth_pro_2 @ git+https://github.com/apple-aiml-research/ml-depth-pro-2@aa389cbb0b74341664ed663a0966c859905cd6c0"],
    "moge3-mlx": ["mlx-vlm==0.7.11"],
    "moge3-torch": ["moge @ git+https://github.com/microsoft/MoGe@74fbce054ebed49800de42d0ad0e83495065719a"],
}
WORKER_PYTHON = "3.12"
WORKER = Path(__file__).parent / "depth_worker.py"
#: Where the valid surface's farthest pixel lands; 0 stays "no surface".
VALID_FLOOR = 0.04
DEFAULT_TIMEOUT = 1800.0  # the first run downloads packages + weights


def default_backend() -> Optional[str]:
    """The backend this machine runs by default, or None. Depth Pro 2 runs anywhere
    torch does, but only a GPU (Apple Silicon or Linux + CUDA) makes it bearable."""
    if (sys.platform == "darwin" and platform.machine() == "arm64") or sys.platform.startswith("linux"):
        return "depthpro2"
    return None


def available() -> tuple[bool, Optional[str]]:
    """Can this machine make depth maps? ``(True, None)``, or ``(False, why not)``."""
    if default_backend() is None:
        return False, "depth maps need macOS on Apple Silicon or Linux with an NVIDIA GPU"
    if _uv() is None:
        return False, "uv is not installed (the depth model runs in its own uv environment)"
    return True, None


def _uv() -> Optional[str]:
    # `uv run` sets UV for its children (the hub runs under it); a GUI-launched
    # process has no shell PATH, so try the usual install spots too.
    for cand in (os.environ.get("UV"), shutil.which("uv"),
                 str(Path.home() / ".local/bin/uv"), str(Path.home() / ".cargo/bin/uv"),
                 "/opt/homebrew/bin/uv", "/usr/local/bin/uv"):
        if cand and Path(cand).is_file():
            return cand
    return None


def run_model(image: PathLike, backend: Optional[str] = None,
              timeout: float = DEFAULT_TIMEOUT) -> tuple[np.ndarray, np.ndarray]:
    """The depth model on *image*: (metric depth float32 H×W, valid mask bool H×W)."""
    backend = backend or default_backend()
    if backend not in SPECS:
        raise RuntimeError(available()[1] or f"unknown depth backend {backend!r}")
    uv = _uv()
    if uv is None:
        raise RuntimeError(available()[1])
    image = Path(image).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="wzrd_depth_") as tmp:
        out = Path(tmp) / "depth.npz"
        cmd = [uv, "run", "--no-project", "--quiet", "--python", WORKER_PYTHON]
        for spec in [*SPECS[backend], "numpy", "pillow"]:
            cmd += ["--with", spec]
        # -I: the worker's folder (this package) must not shadow anything it imports.
        cmd += ["python", "-I", str(WORKER), backend, str(image), str(out)]
        proc = subprocess.run(cmd, cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=timeout)
        if proc.returncode != 0 or not out.exists():
            tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-12:])
            raise RuntimeError(f"depth model failed ({backend}):\n{tail}")
        data = np.load(out)
        return data["depth"].astype(np.float32), data["mask"].astype(bool)


def to_depth_png(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Metric depth + mask → the uint16 map described at the top: inverse depth,
    near = 65535, valid surface ≥ VALID_FLOOR, no surface = 0."""
    good = mask & np.isfinite(depth) & (depth > 0)
    out = np.zeros(depth.shape, dtype=np.float32)
    if good.any():
        inv = 1.0 / depth[good]
        lo, hi = np.percentile(inv, 1), np.percentile(inv, 99)
        n = np.clip((inv - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        out[good] = VALID_FLOOR + (1.0 - VALID_FLOOR) * n
    return np.round(out * 65535.0).astype(np.uint16)


def estimate_depth(image: PathLike, out: PathLike, backend: Optional[str] = None,
                   timeout: float = DEFAULT_TIMEOUT) -> dict:
    """Write *image*'s depth map to *out* (PNG, the image's size). Returns
    ``{depth, backend, seconds, valid_fraction, near_m, far_m}``."""
    import cv2

    backend = backend or default_backend()
    t = time.time()
    depth, mask = run_model(image, backend, timeout)
    h, w = cv2.imread(str(image), cv2.IMREAD_UNCHANGED).shape[:2]
    if depth.shape != (h, w):  # the model answers at the input size; guard anyway
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.png")
    if not cv2.imwrite(str(tmp), to_depth_png(depth, mask)):
        raise RuntimeError(f"could not write {out}")
    tmp.replace(out)
    good = mask & np.isfinite(depth) & (depth > 0)
    return {
        "depth": str(out),
        "backend": backend,
        "seconds": round(time.time() - t, 1),
        "valid_fraction": round(float(good.mean()), 4),
        "near_m": round(float(np.percentile(depth[good], 1)), 2) if good.any() else None,
        "far_m": round(float(np.percentile(depth[good], 99)), 2) if good.any() else None,
    }


def depth_path_for(image: PathLike) -> Path:
    """Where a surface run's depth map goes: `<run>_lit.png` → `<run>_depth.png`."""
    p = Path(image)
    stem = p.stem
    for suffix in ("_lit", "_ambient", "_surface"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return p.with_name(f"{stem}_depth.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("-o", "--out", help="default: <run>_depth.png beside the image")
    ap.add_argument("--backend", choices=sorted(SPECS), help="default: this machine's")
    args = ap.parse_args()
    ok, why = available()
    if not ok and not args.backend:
        sys.exit(why)
    res = estimate_depth(args.image, args.out or depth_path_for(args.image), args.backend)
    print(res)


if __name__ == "__main__":
    main()
