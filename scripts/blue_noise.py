# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""The engine's blue-noise tile (render-core/src/shaders/blue_noise_64.rgba8).

64×64, four channels, each an independent void-and-cluster dither array (Ulichney
1993): every value 0..255 appears 16 times and thresholding at any level leaves
points spread evenly, with no clumps and no grid. Shaders read it with the prelude's
`blue_noise(px)`. Raw RGBA8, row-major, 16384 bytes; deterministic, so re-running
this reproduces the committed file.

    uv run scripts/blue_noise.py            # rewrites the tile
    uv run scripts/blue_noise.py --check    # the committed tile is this script's output
"""
import pathlib
import sys

import numpy as np

N = 64
SIGMA = 1.5


def kernel() -> np.ndarray:
    d = np.minimum(np.arange(N), N - np.arange(N)).astype(np.float64)
    g = np.exp(-(d**2) / (2 * SIGMA**2))
    return np.outer(g, g)  # a wrapped Gaussian centred on (0, 0)


K = kernel()


def splat(energy: np.ndarray, y: int, x: int, sign: float) -> None:
    energy += sign * np.roll(np.roll(K, y, axis=0), x, axis=1)


def tightest(energy: np.ndarray, on: np.ndarray) -> tuple[int, int]:
    """The set point in the densest cluster."""
    e = np.where(on, energy, -np.inf)
    return np.unravel_index(int(np.argmax(e)), e.shape)


def emptiest(energy: np.ndarray, on: np.ndarray) -> tuple[int, int]:
    """The unset point in the largest void."""
    e = np.where(on, np.inf, energy)
    return np.unravel_index(int(np.argmin(e)), e.shape)


def void_and_cluster(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = N * N // 10
    on = np.zeros((N, N), bool)
    on.flat[rng.choice(N * N, count, replace=False)] = True
    energy = np.zeros((N, N))
    for y, x in zip(*np.nonzero(on)):
        splat(energy, y, x, 1.0)
    # Relax the seed pattern: move the tightest point into the largest void until
    # the void it leaves is the largest one.
    while True:
        y, x = tightest(energy, on)
        on[y, x] = False
        splat(energy, y, x, -1.0)
        vy, vx = emptiest(energy, on)
        on[vy, vx] = True
        splat(energy, vy, vx, 1.0)
        if (vy, vx) == (y, x):
            break
    rank = np.zeros((N, N), np.int32)
    # Phase 1: peel the seed pattern, tightest first, ranks count-1 .. 0.
    p, e = on.copy(), energy.copy()
    for r in range(count - 1, -1, -1):
        y, x = tightest(e, p)
        p[y, x] = False
        splat(e, y, x, -1.0)
        rank[y, x] = r
    # Phase 2: fill the largest voids up to half.
    p, e = on.copy(), energy.copy()
    half = N * N // 2
    for r in range(count, half):
        y, x = emptiest(e, p)
        p[y, x] = True
        splat(e, y, x, 1.0)
        rank[y, x] = r
    # Phase 3: the unset points are now the minority; set the tightest of *them*.
    e = np.zeros((N, N))
    for y, x in zip(*np.nonzero(~p)):
        splat(e, y, x, 1.0)
    for r in range(half, N * N):
        y, x = tightest(e, ~p)
        p[y, x] = True
        splat(e, y, x, -1.0)
        rank[y, x] = r
    return (rank * 256 // (N * N)).astype(np.uint8)


if __name__ == "__main__":
    tile = np.stack([void_and_cluster(seed) for seed in (11, 23, 37, 53)], axis=-1)
    out = pathlib.Path(__file__).resolve().parent.parent / "render-core/src/shaders/blue_noise_64.rgba8"
    if "--check" in sys.argv:
        sys.exit(0 if out.read_bytes() == tile.tobytes() else "the committed tile differs from this script's output")
    out.write_bytes(tile.tobytes())
    # How blue it is: the share of spectral energy below a quarter of Nyquist (white
    # noise: about 0.05; a good tile: well under 0.01).
    for c in range(4):
        f = np.abs(np.fft.fftshift(np.fft.fft2(tile[..., c] / 255.0 - 0.5))) ** 2
        yy, xx = np.indices((N, N)) - N // 2
        low = f[np.hypot(yy, xx) < N / 8].sum() / f.sum()
        print(f"channel {c}: low-frequency energy {low:.4f}")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
