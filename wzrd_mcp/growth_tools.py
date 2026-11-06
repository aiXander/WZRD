"""Growth as mask videos for TextureFlow: `growth_mask`.

A fill that grows from seeds across the wall is one image, each pixel's arrival
time (`wzrd.growth`); this tool solves it on the open show's surface and renders
the growth as a looping video at TextureFlow's own frame rate. The headline use
is `texture_flow(diffusion_mask=<video>)`: content materialises along the
growing front and clears with it, while black stays black. Free: no spend.
"""

from __future__ import annotations

import asyncio
from typing import Literal, Optional, Union

import numpy as np
from fastmcp import Context
from fastmcp.exceptions import ToolError

from . import assets, library, provenance
from .server import tool

# texture_flow with no control_input loops the endpoint's built-in 4 s black clip and
# rounds n_seconds up to whole loops (capped at 1.25x): 10 s renders 12 s, 9 s 11.25 s.
_TF_EXACT_S = 4
_STARTS = ("deepest", "pale", "bottom", "top", "spread", "random")


def _crop_box(img: np.ndarray, box: list[int]) -> np.ndarray:
    """*img* (canvas-sized) cut to *box* [x0, y0, x1, y1]; a box past the canvas
    reads 0 out there, as `provenance.region_inputs` cuts it."""
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = img.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0, *img.shape[2:]), img.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def _grey(path: str, size: tuple[int, int]) -> np.ndarray:
    """A picture as float 0..1 greyscale at *size* (w, h)."""
    import cv2

    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ToolError(f"could not read {path} as an image")
    if (g.shape[1], g.shape[0]) != tuple(size):
        g = cv2.resize(g, tuple(size), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32) / 255.0


def _solve(domain_src: Optional[str], region: Optional[str], seeds: Union[int, list[list[float]]], start: str,
           texture: float, grain: float, follow: Optional[str], follow_gain: float, rng_seed: int,
           every_island: bool) -> dict:
    """The arrival field on the show's canvas (or a region's box), in a worker thread."""
    import cv2

    from wzrd import conditioning, growth

    s = conditioning.Surface(provenance._pack_json().parent)
    w, h = s.size
    domain = s.covered if domain_src is None else _grey(domain_src, (w, h)) >= 0.5
    if follow:
        feature = _grey(follow, (w, h))
    else:
        maps = assets.list_maps()
        feature = (_grey(maps["edges_canny"]["path"], (w, h)) if "edges_canny" in maps
                   else conditioning.edges_canny(s).astype(np.float32) / 255.0)
    box = None
    if region:
        ri = provenance.region_inputs(region)
        box = ri["source_box"]
        bw, bh = box[2] - box[0], box[3] - box[1]
        region_mask = cv2.imread(ri["mask"], cv2.IMREAD_GRAYSCALE)
        if (region_mask.shape[1], region_mask.shape[0]) != (bw, bh):
            region_mask = cv2.resize(region_mask, (bw, bh), interpolation=cv2.INTER_NEAREST)
        domain = _crop_box(domain.astype(np.uint8), box).astype(bool) & (region_mask >= 128)
        feature = _crop_box(feature, box)
    if not domain.any():
        raise ToolError("the domain is empty: nothing for growth to fill (check `domain` and `region`)")

    rng = np.random.default_rng(rng_seed)
    oy, ox = (box[1], box[0]) if box else (0, 0)
    if isinstance(seeds, list):
        pts = [(int(round(v * h)) - oy, int(round(u * w)) - ox) for u, v in seeds]
        inside = [p for p in pts if 0 <= p[0] < domain.shape[0] and 0 <= p[1] < domain.shape[1] and domain[p]]
        if not inside:
            raise ToolError("none of the seeds lands inside the domain: seeds are [u, v] canvas points, 0..1")
        seed_pts = inside
    else:
        k = int(seeds)
        if start == "deepest":
            dt = cv2.distanceTransform(np.pad(domain.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            seed_pts = growth.seeds_spread(domain, k, weight=dt, rng=rng)
        elif start == "pale":
            refl = conditioning._reflectance(s)
            seed_pts = growth.seeds_spread(domain, k, weight=_crop_box(refl, box) if box else refl, rng=rng)
        elif start == "spread":
            seed_pts = growth.seeds_spread(domain, k, rng=rng)
        elif start == "random":
            seed_pts = growth.seeds_random(domain, k, rng=rng)
        elif start == "bottom":
            seed_pts = growth.seeds_bottom(domain)
        else:
            seed_pts = growth.seeds_top(domain)
    n_asked = len(seed_pts)
    if every_island:  # a mask should bloom on every island; territories keep only the seeds asked for
        seed_pts = growth.seed_islands(domain, seed_pts)
    cost = growth.cost_field(domain.shape, texture=texture, grain=grain, follow=growth.steer(feature),
                             follow_gain=follow_gain, rng=rng)
    T, source = growth.arrival(domain, seed_pts, cost)
    return {"T": T, "source": source, "domain": domain, "seeds": seed_pts[:n_asked], "box": box,
            "island_seeds": len(seed_pts) - n_asked}


def _from_order(order: str, region: Optional[str]) -> dict:
    """A growth map (white = first, 0 = never lit) as the arrival order, at the
    canvas or cut to *region*'s box: no solve."""
    import cv2

    from wzrd import growth

    cw, ch = _canvas()
    g = cv2.imread(order, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ToolError(f"could not read {order} as an image")
    if (g.shape[1], g.shape[0]) != (cw, ch):
        g = cv2.resize(g, (cw, ch), interpolation=cv2.INTER_NEAREST)  # an order never blends
    box = provenance.region_inputs(region)["source_box"] if region else None
    if box:
        g = _crop_box(g, box)
    t = growth.decode(g)
    if not np.isfinite(t).any():
        raise ToolError("the order map lights nothing (all black): pass a growth map, white = first")
    T = np.where(np.isfinite(t), t, np.inf).astype(np.float32)
    return {"T": T, "source": np.where(np.isfinite(t), 0, -1).astype(np.int32), "domain": np.ones(t.shape, bool),
            "seeds": [], "box": box, "island_seeds": 0}


@tool(title="Growth mask", tags={"content"}, dest_arg=True)
async def growth_mask(
    domain: Optional[str] = None,
    region: Optional[str] = None,
    seeds: Union[int, list[list[float]]] = 1,
    start: Literal["deepest", "pale", "bottom", "top", "spread", "random"] = "deepest",
    texture: float = 1.0,
    grain: float = 3.0,
    follow: Optional[str] = None,
    follow_gain: float = 10.0,
    seconds: float = 8.0,
    fps: float = 8.0,
    cycle: Literal["wipe", "pingpong"] = "wipe",
    hold: float = 0.12,
    hold_full: Optional[float] = None,
    hold_empty: Optional[float] = None,
    soft: float = 0.02,
    output: Literal["mask", "territories", "front"] = "mask",
    seed: Optional[int] = None,
    order: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """Render organic growth across the show's wall as a looping video for TextureFlow: a fill that spreads from seeds along the architecture, holds, and clears. Free, no spend.

    Main use: texture_flow(diffusion_mask=<video>, n_seconds=<seconds>) with NO control_input:
    the style materialises along the growing front and clears with it, black stays black
    (the model draws the mask's black shapes as dark silhouettes). Load skill `textureflow`
    first: its Setups section has the recipes. The loop starts and ends empty (no seam).

    Reply: `video`; `mask` (for territories / front: the matching white-on-black growth, pass
    it as diffusion_mask so the unclaimed wall stays black); `arrival` (16-bit PNG, 0 = never
    lit, 1..65535 = first..last); `frames`, `seconds`, `coverage` (share of the domain
    reached), `seeds` ([u, v] canvas points used, or just the edge for start bottom/top; mask and front also seed every island the seeds can't reach: `island_seeds`), `seed` (pass it back to remake a look);
    `size` ([w, h]: texture_flow's output_width/output_height);
    territories add `styles_needed` (seeds + 1) and `style_order`.

    Args:
        domain: Where growth may go, white = may grow ("map:<id>", "asset:<name>", a path or URL). Default the show's lit wall; "map:surface_pale" blooms only on pale stone.
        region: A region id or "group:<id>": the domain cut to that target's box, the same box texture_flow(region=) and show_info(region=)'s mask use. Render with output_width/output_height = the box size.
        seeds: How many seeds (1-5 for territories), or a list of [u, v] canvas points (0..1, from the top left).
        start: Where counted seeds go: deepest (the domain's deepest inside points, spread), pale (the palest stone), bottom / top (every column's lowest / highest point: a climb or a descent; not for territories), spread (farthest-point over the whole domain: the first seed is its deepest inside point, as with deepest, the rest as far from it and the edges as they get), random.
        texture: How organic the front is: 0 = a clean geodesic wave, 1 = fingers and clouds, 2 = wild.
        grain: Size of the fingers, in noise cells per frame height: low = coarse. TextureFlow erases detail below about 1/100 of the frame width, so keep it coarse (2-6).
        follow: A map to steer by ("map:<id>", white = the feature). Default the show's edges (map:edges_canny).
        follow_gain: > 0 the front hugs the feature and creeps around it (10 = strongly); < 0 it races along it first (-1); 0 ignores it.
        seconds: Loop length. Set it to texture_flow's n_seconds, or the loop jumps mid-growth; a multiple of 4 (4, 8, 12, 16), the lengths texture_flow renders exactly without a control_input.
        fps: Frame rate. TextureFlow resamples every input to 8 fps, so 8 (the default) for it.
        cycle: wipe = fill, hold, clear in the same order, rest; pingpong = fill, hold, shrink back, rest.
        hold: Share of the loop held fully grown, and again held empty (0-0.4).
        hold_full: Share held fully grown, set apart from the empty rest (either one alone takes `hold` for the other; the two together at most 0.9). E.g. hold_full=0.5, hold_empty=0.02: fill a quarter, full white half the loop, clear a quarter, a brief black rest.
        hold_empty: Share held empty at the end of the loop (see hold_full); keep it > 0 (a couple of frames) so the loop ends black.
        soft: Softness of the front, as a share of the loop (TextureFlow blurs its mask anyway).
        output: mask = white where grown (→ diffusion_mask); territories = one grey per seed in rising lightness, unclaimed black (→ control_input with map_shape_input_to_ip_masks=true, plus the reply's `mask` as diffusion_mask); front = only the growing edge as a bright line (→ control_input; experimental).
        seed: Random seed for the noise and seed placement; omit for a random one.
        order: A ready growth order to render instead of solving one: a growth map ("map:growth_show_<n>", the show's own curated orders that show_info names, or "map:growth_regions" etc.; white = first, black = never). Seeds, start, texture, grain, follow and domain are then ignored; output mask or front only.
    """
    from wzrd import growth

    if order and output == "territories":
        raise ToolError("territories need seeds: an `order` map has none; use output mask or front")
    if output == "territories" and start in ("bottom", "top") and not isinstance(seeds, list):
        raise ToolError("territories need a few seeds: start bottom/top makes one per column; use deepest, pale, spread or random")
    n_seeds = len(seeds) if isinstance(seeds, list) else int(seeds)
    if n_seeds < 1:
        raise ToolError("seeds must be at least 1")
    if output == "territories" and n_seeds > growth.MAX_TERRITORIES:
        raise ToolError(f"territories take at most {growth.MAX_TERRITORIES} seeds (TextureFlow takes 6 style images, one is the unclaimed wall)")
    if not 0 <= hold <= 0.4:
        raise ToolError("hold must be 0-0.4")
    if (hold_full is not None or hold_empty is not None):
        hf = hold if hold_full is None else hold_full
        he = hold if hold_empty is None else hold_empty
        if hf < 0 or he < 0 or hf + he > growth.MAX_HOLDS:
            raise ToolError(f"hold_full and hold_empty must be >= 0 and together at most {growth.MAX_HOLDS}")
    if seconds <= 0 or fps <= 0:
        raise ToolError("seconds and fps must be positive")
    rng_seed = int(seed) if seed is not None else int(np.random.default_rng().integers(0, 2**31 - 1))

    if order:
        f = await asyncio.to_thread(_from_order, order, region)
    else:
        f = await asyncio.to_thread(_solve, domain, region, seeds, start, texture, grain, follow, follow_gain, rng_seed,
                                  output != "territories")
    T, source, dom, box = f["T"], f["source"], f["domain"], f["box"]
    t = growth.equalise(T)
    stem = f"growth_{output}"
    video = library.output_path("growth_mask", ".mp4", name=stem)
    kw = dict(seconds=seconds, fps=fps, cycle=cycle, hold=hold, soft=soft, hold_full=hold_full, hold_empty=hold_empty)
    await asyncio.to_thread(growth.write_video, growth.frames(t, output=output, source=source, **kw), video, fps)
    reply: dict = {"video": video}
    if output != "mask":
        reply["mask"] = library.output_path("growth_mask", ".mp4", name="growth_mask")
        await asyncio.to_thread(growth.write_video, growth.frames(t, output="mask", **kw), reply["mask"], fps)
    reply["arrival"] = await asyncio.to_thread(growth.arrival_png, t, library.output_path("growth_mask", ".png", name="growth_arrival"))

    h, w = dom.shape
    oy, ox = (box[1], box[0]) if box else (0, 0)
    cw, ch = _canvas()
    reply.update({
        "frames": int(round(seconds * fps)), "seconds": seconds, "fps": fps,
        "size": [w - w % 2, h - h % 2],
        "coverage": round(float(np.isfinite(T[dom]).mean()), 4),
        "seeds": (f"{start} ({len(f['seeds'])} points, one per column)"
                  if start in ("bottom", "top") and f["seeds"] and not isinstance(seeds, list) else
                  [[round((x + ox) / cw, 4), round((y + oy) / ch, 4)] for y, x in f["seeds"]]),
        "seed": rng_seed,
    })
    if output == "mask" and seconds % _TF_EXACT_S:  # territories / front ride as the control_input: exact
        reply["warning"] = (f"texture_flow without a control_input renders only multiples of {_TF_EXACT_S} s "
                            f"exactly: n_seconds={seconds:g} comes out longer and this mask restarts mid-clip. "
                            f"Use seconds = {_TF_EXACT_S * max(1, round(seconds / _TF_EXACT_S))} (and the same n_seconds).")
    if f["island_seeds"]:
        reply["island_seeds"] = f["island_seeds"]  # islands no seed reached got their own, deepest point
    if region:
        reply["region"] = region
        reply["source_box"] = box
    if output == "territories":
        reply["styles_needed"] = n_seeds + 1
        reply["style_order"] = ("images[0] = the unclaimed wall (black, any image), images[k] = seed k's territory "
                                f"(greys {growth.territory_greys(n_seeds)}, darkest first)")
    reply["_provenance"] = {"est_usd": {}, **(provenance.region_meta(region) if region else {})}
    return reply


def _canvas() -> tuple[int, int]:
    import json

    return tuple(json.loads(provenance._pack_json().read_text())["projector_resolution"])  # type: ignore[return-value]
