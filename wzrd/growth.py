"""
Growth fields: organic shape filling as one image.

A fill that grows from seeds and lights every pixel exactly once is fully
described by **when each pixel lights up** (its arrival time). Any frame of the
animation is a threshold of that one image (``lit = t < phase``), so speed,
reverse, hold, the clearing order, a glowing front and scrubbing by a knob are
all cheap thresholds on it: shaders do them live (the ``growth_*`` conditioning
maps), and :func:`frames` renders them as mask videos (TextureFlow's
``diffusion_mask``, the ``growth_mask`` MCP tool).

Arrival time is first-passage percolation: Dijkstra over an 8-neighbour grid
whose edge weight is the mean per-pixel cost to cross. Correlated noise in the
cost (:func:`cost_field`) gives fingers and clouds instead of a boxy blob;
edges in it make the front hug the architecture (``follow_gain > 0``) or race
along its lines (``< 0``). :func:`equalise` rank-normalises the time so the lit
area grows at a constant rate. Work at the canvas size: downscaling blurs thin
region borders and the fill leaks through them.

Pure functions, no show knowledge; every random draw comes from the ``rng`` the
caller passes, so a field is reproducible.

Usage::

    python -m wzrd.growth mask.png -o out/ --seeds 3 --seconds 8   # a mask video + the arrival PNG
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]
Seed = Tuple[int, int]  # (y, x)

CYCLES = ("wipe", "pingpong")
OUTPUTS = ("mask", "territories", "front")
#: Most seeds a territories video can carry: TextureFlow takes at most 6 style
#: images, and style 1 is the unclaimed (black) wall.
MAX_TERRITORIES = 5

# (dy, dx, length): the 4 forward offsets of an 8-neighbourhood (undirected graph)
_OFFS = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5))


# ──────────────────────────────────────────────────────────────────────────────
# Arrival time
# ──────────────────────────────────────────────────────────────────────────────

def arrival(domain: np.ndarray, seeds: Sequence[Seed], cost: np.ndarray, *,
            barriers: Optional[np.ndarray] = None,
            delays: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """When the growth from *seeds* reaches each pixel of *domain*.

    *domain* bool HxW (where growth may go); *seeds* (y, x) points (ones outside
    the domain are ignored); *cost* float HxW > 0, the time to cross a pixel.
    *barriers*: an int label map; no step between pixels of different labels
    (regions grow apart). *delays*: a start offset per seed (staggered blooms).

    Returns float32 ``T`` (inf = unreachable) and int32 ``source`` (the index into
    *seeds* of the seed that got there first, -1 = unreachable)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    domain = np.asarray(domain, bool)
    h, w = domain.shape
    n = h * w
    T = np.full((h, w), np.inf, np.float32)
    source = np.full((h, w), -1, np.int32)
    keep = [i for i, (y, x) in enumerate(seeds) if 0 <= y < h and 0 <= x < w and domain[y, x]]
    if not keep:
        return T, source
    cost = np.asarray(cost, np.float32)
    idx = np.arange(n, dtype=np.int64).reshape(h, w)
    rows, cols, wts = [], [], []
    for dy, dx, length in _OFFS:
        ya, yb = max(0, -dy), h - max(0, dy)
        xa, xb = max(0, -dx), w - max(0, dx)
        a = (slice(ya, yb), slice(xa, xb))
        b = (slice(ya + dy, yb + dy), slice(xa + dx, xb + dx))
        ok = domain[a] & domain[b]
        if barriers is not None:
            ok &= barriers[a] == barriers[b]
        rows.append(idx[a][ok])
        cols.append(idx[b][ok])
        wts.append(length * 0.5 * (cost[a][ok] + cost[b][ok]))
    src = np.array([seeds[i][0] * w + seeds[i][1] for i in keep], np.int64)
    if delays is None:
        # several seeds on one pixel: Dijkstra wants each source once
        src, first = np.unique(src, return_index=True)
        keep = [keep[i] for i in first]
        g = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        d, _, s = dijkstra(g, directed=False, indices=src, min_only=True, return_predecessors=True)
        lookup = np.full(n, -1, np.int32)
        lookup[src] = keep
        source = np.where(s >= 0, lookup[np.maximum(s, 0)], -1).astype(np.int32).reshape(h, w)
        return d.reshape(h, w).astype(np.float32), source
    # Staggered starts: a super-source with one edge per seed, weighted by its delay
    # (+ a hair, since a zero weight is no edge in a sparse matrix).
    sup = n
    dl = np.asarray(delays, np.float64)[keep]
    rows.append(np.full(len(src), sup))
    cols.append(src)
    wts.append(dl - dl.min() + 1e-6)
    g = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 1, n + 1))
    d, pred = dijkstra(g, directed=False, indices=sup, return_predecessors=True)
    d, pred = d[:n] + dl.min(), pred[:n]
    # Which seed: follow the predecessors to the node hanging off the super-source
    # (pointer doubling: log2(path length) steps over the whole canvas).
    root = np.where((pred == sup) | (pred < 0), np.arange(n), pred)
    while True:
        nxt = root[root]
        if np.array_equal(nxt, root):
            break
        root = nxt
    lookup = np.full(n, -1, np.int32)
    lookup[src] = keep
    s = np.where(np.isfinite(d), lookup[root], -1)
    return d.reshape(h, w).astype(np.float32), s.astype(np.int32).reshape(h, w)


def fbm(shape: Tuple[int, int], base: float, octaves: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth correlated noise ~N(0, 1): *octaves* upsampled random grids, the
    coarsest with *base* cells per image height, each next one twice as fine."""
    h, w = shape
    out = np.zeros(shape, np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = base * (2 ** o)
        gh = max(2, int(cells) + 2)
        gw = max(2, int(cells * w / h) + 2)
        grid = rng.standard_normal((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.55
    out /= total
    return (out - out.mean()) / (out.std() + 1e-6)


def steer(feature: np.ndarray) -> np.ndarray:
    """A feature map (an edge map, white = the feature) as a steering field for
    :func:`cost_field`: float, blurred σ 1.5 px so a 1 px line has some reach,
    normalised to max 1."""
    f = np.asarray(feature, np.float32)
    if f.ndim == 3:
        f = f.mean(axis=2)
    f = cv2.GaussianBlur(f, (0, 0), 1.5)
    top = float(f.max())
    return f / top if top > 0 else f


def cost_field(shape: Tuple[int, int], *, texture: float = 1.0, grain: float = 8.0,
               follow: Optional[np.ndarray] = None, follow_gain: float = 10.0,
               rng: np.random.Generator) -> np.ndarray:
    """The per-pixel time to cross. ``exp(texture · fbm)`` (0 = a clean geodesic
    wave; 1 = fingers and clouds) times a follow term from *follow* (0..1, see
    :func:`steer`): ``follow_gain > 0`` → ``1 + g·f`` (slow at the feature: the
    front hugs and creeps around it), ``< 0`` → ``1 / (0.04 + |g|·f)`` (fast
    along it: the front races along the lines first). *grain* = the coarsest
    noise's cells per image height (lower = coarser fingers)."""
    c = np.exp(texture * fbm(shape, grain, 5, rng)) if texture else np.ones(shape, np.float32)
    if follow is not None and follow_gain:
        f = np.asarray(follow, np.float32)
        c = c * ((1.0 + follow_gain * f) if follow_gain > 0 else 1.0 / (0.04 + abs(follow_gain) * f))
    return c.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Seeds
# ──────────────────────────────────────────────────────────────────────────────

def seeds_deepest(domain: np.ndarray, labels: Optional[np.ndarray] = None, min_area: int = 200) -> List[Seed]:
    """One seed per connected island of *domain* (per label of *labels* if given:
    islands are then split by label), at its deepest point (the distance
    transform's max). Islands under *min_area* pixels get none."""
    domain = np.asarray(domain, bool)
    if labels is None:
        parts = [domain]
    else:
        parts = [domain & (labels == v) for v in np.unique(labels[domain])]
    out = []
    for part in parts:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            x, y, bw, bh = (int(v) for v in stats[i, :4])
            m = np.pad((lab[y:y + bh, x:x + bw] == i).astype(np.uint8), 1)
            dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)[1:-1, 1:-1]
            j = np.unravel_index(int(np.argmax(dt)), dt.shape)
            out.append((y + int(j[0]), x + int(j[1])))
    return out


def seed_islands(domain: np.ndarray, seeds: Sequence[Seed], min_area: int = 20) -> List[Seed]:
    """*seeds* plus the deepest point of every island of *domain* none of them is
    on (islands under *min_area* pixels excepted): one seed reaches only its own
    connected island, so this makes the whole domain grow."""
    domain = np.asarray(domain, bool)
    _, lab = cv2.connectedComponents(domain.astype(np.uint8), connectivity=8)
    have = {int(lab[y, x]) for y, x in seeds}
    return list(seeds) + [p for p in seeds_deepest(domain, min_area=min_area) if int(lab[p]) not in have]


def seeds_spread(domain: np.ndarray, k: int, weight: Optional[np.ndarray] = None, *,
                 rng: np.random.Generator) -> List[Seed]:
    """*k* seeds spread over *domain* by farthest-point sampling, among its pixels
    where *weight* is high (its top 30 %; all of the domain without one). The
    distances start from the domain's distance transform, so its border counts
    as an already-placed seed: no seeds on the edge of the frame or the wall."""
    domain = np.asarray(domain, bool)
    cand = domain
    if weight is not None and (domain & (weight > 0)).any():
        wv = weight[domain & (weight > 0)]
        cand = domain & (weight >= np.percentile(wv, 70))
    pts = np.argwhere(cand)
    if not len(pts) or k <= 0:
        return []
    if len(pts) > 200_000:  # plenty for picking a handful of points
        pts = pts[rng.choice(len(pts), 200_000, replace=False)]
    dt = cv2.distanceTransform(np.pad(domain.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    d = dt[pts[:, 0], pts[:, 1]].astype(np.float64) ** 2
    out = []
    for _ in range(min(k, len(pts))):
        j = int(np.argmax(d))
        p = pts[j]
        out.append((int(p[0]), int(p[1])))
        d = np.minimum(d, ((pts - p) ** 2).sum(axis=1))
    return out


def seeds_bottom(domain: np.ndarray) -> List[Seed]:
    """The lowest domain pixel of every column (growth that rises from the ground)."""
    domain = np.asarray(domain, bool)
    h = domain.shape[0]
    cols = np.flatnonzero(domain.any(axis=0))
    ys = h - 1 - np.argmax(domain[::-1, cols], axis=0)
    return [(int(y), int(x)) for y, x in zip(ys, cols)]


def seeds_top(domain: np.ndarray) -> List[Seed]:
    """The highest domain pixel of every column (growth that comes down)."""
    domain = np.asarray(domain, bool)
    cols = np.flatnonzero(domain.any(axis=0))
    ys = np.argmax(domain[:, cols], axis=0)
    return [(int(y), int(x)) for y, x in zip(ys, cols)]


def seeds_random(domain: np.ndarray, k: int, *, rng: np.random.Generator) -> List[Seed]:
    """*k* seeds at random domain pixels."""
    pts = np.argwhere(np.asarray(domain, bool))
    if not len(pts):
        return []
    pick = rng.choice(len(pts), min(k, len(pts)), replace=False)
    return [(int(pts[i][0]), int(pts[i][1])) for i in pick]


# ──────────────────────────────────────────────────────────────────────────────
# Time
# ──────────────────────────────────────────────────────────────────────────────

def equalise(T: np.ndarray, parts: Optional[np.ndarray] = None) -> np.ndarray:
    """Rank-normalise arrival times to 0..1 (nan where unreachable), so the lit
    area grows at a constant rate. Per value of *parts* if given: every part then
    starts at 0 and finishes at 1 together."""
    out = np.full(T.shape, np.nan, np.float32)
    fin = np.isfinite(T)
    groups = [fin] if parts is None else [fin & (parts == v) for v in np.unique(parts[fin])]
    for m in groups:
        t = T[m]
        if t.size == 1:
            out[m] = 0.0
            continue
        rank = np.empty(t.size, np.float32)
        rank[np.argsort(t, kind="stable")] = np.arange(t.size, dtype=np.float32) / (t.size - 1)
        out[m] = rank
    return out


def encode(t: np.ndarray) -> np.ndarray:
    """The growth-map encoding: white = lights first. ``255`` = first … ``1`` =
    last, ``0`` = never lit (``v = 255 − round(254·t)``), uint8 HxW. A shader
    decodes ``t = (1 − r)·255/254`` for ``r ≥ 0.5/255``."""
    fin = np.isfinite(t)
    v = np.zeros(t.shape, np.uint8)
    v[fin] = (255 - np.round(254 * np.clip(t[fin], 0, 1))).astype(np.uint8)
    return v


def decode(v: np.ndarray) -> np.ndarray:
    """:func:`encode` undone: float 0..1, nan where 0 (never lit)."""
    v = np.asarray(v)
    if v.ndim == 3:
        v = v[..., 0]
    out = np.full(v.shape, np.nan, np.float32)
    lit = v > 0
    out[lit] = (255 - v[lit].astype(np.float32)) / 254.0
    return out


def arrival_png(t: np.ndarray, path: PathLike) -> str:
    """The whole animation in one 16-bit PNG: 0 = never lit, 1 … 65535 = first … last."""
    fin = np.isfinite(t)
    out = np.zeros(t.shape, np.uint16)
    out[fin] = (1 + np.round(np.clip(t[fin], 0, 1) * 65534)).astype(np.uint16)
    cv2.imwrite(str(path), out)
    return str(path)


# ──────────────────────────────────────────────────────────────────────────────
# Frames
# ──────────────────────────────────────────────────────────────────────────────

def territory_greys(n: int) -> List[int]:
    """The grey of each seed's territory: rising lightness in seed order
    (``round(255·(k+1)/n)``; 3 seeds → 85, 170, 255). TextureFlow sorts its style
    clusters dark → light, so style 1 = black (unclaimed) and style k+1 = seed k."""
    return [int(round(255 * (k + 1) / n)) for k in range(n)]


#: Most of a loop the two holds (full + empty) may take together.
MAX_HOLDS = 0.9


def _holds(hold: float, hold_full: Optional[float], hold_empty: Optional[float]) -> Tuple[float, float]:
    """(held full, held empty) shares of the loop. Neither given: *hold* each,
    clipped to 0..0.45 (the old symmetric behaviour); else the one not given is *hold*."""
    if hold_full is None and hold_empty is None:
        h = float(np.clip(hold, 0.0, 0.45))
        return h, h
    hf = float(hold if hold_full is None else hold_full)
    he = float(hold if hold_empty is None else hold_empty)
    if hf < 0 or he < 0 or hf + he > MAX_HOLDS:
        raise ValueError(f"hold_full and hold_empty must be >= 0 and sum to at most {MAX_HOLDS}, got {hf}, {he}")
    return hf, he


def _edges(phase: float, cycle: str, hold_full: float, hold_empty: float, soft: float) -> Tuple[float, float]:
    """(lead, trail) at *phase* 0..1 of a cycle: lit = trail ≤ t < lead.
    Both cycles start and end empty: fill, hold full, clear, hold empty; the
    fill and the clear split what the holds leave, equally."""
    fill = (1.0 - (hold_full + hold_empty)) / 2  # == (1 - 2·hold) / 2 bit for bit when the holds match
    full_lead, empty_trail = 1.0 + soft, -soft
    if phase < fill:
        return phase / fill * full_lead, empty_trail
    if phase < fill + hold_full:
        return full_lead, empty_trail
    if phase < 2 * fill + hold_full:
        u = (phase - fill - hold_full) / fill
        if cycle == "wipe":  # clears in the same order it grew
            return full_lead, empty_trail + u * (1.0 + 2 * soft)
        return (1.0 - u) * full_lead, empty_trail  # pingpong: shrinks back
    return 0.0, empty_trail


def frames(t: np.ndarray, *, seconds: float, fps: float, cycle: str = "wipe", hold: float = 0.12,
           soft: float = 0.01, output: str = "mask", source: Optional[np.ndarray] = None,
           hold_full: Optional[float] = None, hold_empty: Optional[float] = None) -> Iterator[np.ndarray]:
    """The growth as ``round(seconds·fps)`` uint8 HxW frames, one closed loop
    (first and last frames empty, so a looped clip has no seam).

    *t*: an equalised field (0..1, nan = never). *cycle*: ``wipe`` (fill, hold,
    clear in the same order, rest) or ``pingpong`` (fill, hold, shrink back,
    rest); *hold* = the share of the loop held full and held empty, each
    (0..0.45). *hold_full* / *hold_empty* set the two apart (either one alone
    takes *hold* for the other; together at most :data:`MAX_HOLDS`): e.g.
    ``hold_full=0.5, hold_empty=0.02`` = fill 24 %, full 50 %, clear 24 %, a
    short black rest. The fill and the clear always split the rest equally.
    *soft*: the front's softness as a share of the timeline.

    *output*: ``mask`` (white = grown); ``territories`` (one grey per seed from
    :func:`territory_greys`, hard-edged; needs *source*, the seed per pixel);
    ``front`` (only the growing / clearing edge, a bright line)."""
    if cycle not in CYCLES:
        raise ValueError(f"cycle must be one of {CYCLES}, got {cycle!r}")
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {OUTPUTS}, got {output!r}")
    hf, he = _holds(hold, hold_full, hold_empty)
    soft = max(float(soft), 1e-4)
    tt = np.where(np.isfinite(t), t, 9.0).astype(np.float32)  # never lit: past every lead
    lut = None
    if output == "territories":
        if source is None:
            raise ValueError("territories needs the source map (which seed reached each pixel)")
        n_seeds = int(source.max()) + 1
        lut = np.zeros(n_seeds + 1, np.uint8)  # index 0 = unreached (source -1)
        lut[1:] = territory_greys(max(1, n_seeds))
        src = source.astype(np.int64) + 1
    n = max(1, int(round(seconds * fps)))
    width = max(4 * soft, 0.015)
    for i in range(n):
        lead, trail = _edges(i / n, cycle, hf, he, soft)
        if output == "territories":
            on = (tt < lead) & (tt >= trail)
            yield np.where(on, lut[src], 0).astype(np.uint8)
            continue
        on = np.clip((lead - tt) / soft, 0, 1) * np.clip((tt - trail) / soft, 0, 1)
        if output == "front":
            line = np.zeros_like(tt)
            if 0 < lead <= 1.0:  # growing (or shrinking back)
                line = np.exp(-(((lead - tt) / width) ** 2)) * (tt < lead + soft)
            if 0 < trail < 1.0:  # a wipe's clearing edge
                line = np.maximum(line, np.exp(-(((tt - trail) / width) ** 2)) * (tt >= trail - soft))
            on = line * (tt < 2)
        yield np.clip(on * 255 + 0.5, 0, 255).astype(np.uint8)


def write_video(frame_iter, path: PathLike, fps: float, codec: str = "libx264") -> str:
    """Encode greyscale frames to *path* through :class:`wzrd.utils.VideoWriter`
    (near-lossless crf 12; *codec* is a parameter, never a platform encoder)."""
    from .utils import VideoWriter
    import itertools
    it = iter(frame_iter)
    first = next(it)
    h, w = first.shape[:2]
    with VideoWriter(path, w, h, fps, crf=12, codec=codec) as vw:
        for f in itertools.chain([first], it):
            vw.write(np.repeat(f[..., None], 3, axis=2) if f.ndim == 2 else f)
    return str(path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _cli() -> None:
    ap = argparse.ArgumentParser(prog="python -m wzrd.growth", description=__doc__.split("\n\n")[0])
    ap.add_argument("domain", help="a mask image: white = where growth may go")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds (spread over the domain)")
    ap.add_argument("--follow", help="a feature map to steer by (e.g. edges_canny.png)")
    ap.add_argument("--follow-gain", type=float, default=10.0)
    ap.add_argument("--texture", type=float, default=1.0)
    ap.add_argument("--grain", type=float, default=8.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--cycle", choices=CYCLES, default="wipe")
    ap.add_argument("--output", choices=OUTPUTS, default="mask")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    g = cv2.imread(a.domain, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise SystemExit(f"could not read {a.domain}")
    domain = g >= 128
    rng = np.random.default_rng(a.seed)
    follow = None
    if a.follow:
        f = cv2.imread(a.follow, cv2.IMREAD_GRAYSCALE)
        follow = steer(cv2.resize(f, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST))
    seeds = seeds_spread(domain, a.seeds, rng=rng)
    cost = cost_field(domain.shape, texture=a.texture, grain=a.grain, follow=follow, follow_gain=a.follow_gain, rng=rng)
    T, src = arrival(domain, seeds, cost)
    t = equalise(T)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arrival_png(t, out / "arrival.png")
    write_video(frames(t, seconds=a.seconds, fps=a.fps, cycle=a.cycle, output=a.output, source=src),
                out / f"growth_{a.output}.mp4", a.fps)
    print(f"{len(seeds)} seeds, reached {np.isfinite(t[domain]).mean():.0%} of the domain -> {out}")


if __name__ == "__main__":
    _cli()
