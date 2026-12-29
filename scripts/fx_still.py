#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["wgpu>=0.20", "numpy", "pillow"]
# ///
"""Render library effects (clip effects and generators) on still frames, offscreen: no engine, no window, no screen.

Composes `MAP_* constants + effect_prelude + wall_model + shader.wgsl + effect_main`
(+ the modules the shader `#import`s, `shaders/modules/`)
exactly as the engine does (`gpu/effect_shader.rs::compose_shader`) and draws one full-canvas region
into a linear float target, so what comes out is what the projector gets (minus the
warp and masters). wgpu-py's naga isn't the engine's: a pass here doesn't prove the
engine compiles it, the `region_scissor_is_bit_identical_for_every_shipped_effect`
test does.

Surface reads (`surface_lit/dark/albedo/depth/flow/normal/coverage`, `conditioning`,
the old `sample_depth` / `sample_image_alt`) read nothing by default: every surface
texture is a zero dummy and its flags are 0. `--show projects/<show>` bakes that
show's pack (its scene.json `pack`) into the wall bundle like the engine
(`surface.rs::bake_bundle`, at this canvas) and loads its `conditioning/` maps when
`maps.json` names that pack; `--pack <dir>` picks another pack (no maps without
`--show`). `region_sdf` reads +1 (deep inside) everywhere: one full-canvas region.

Memory (shader-memory K1, K11): an effect whose body defines `fn update(uv)` gets
`effect_update.wgsl` appended and a second pipeline (`fs_update` into an `rgba16float`
memory, no blending). Its memory covers the whole canvas (`layer_box` = (0, 0, 1, 1),
the one full-canvas region), starts at 0, and is warmed up before every still: the
engine's frames at a fixed `state.dt` = 1/60 s, each an update into one of two
ping-pong textures (`sample_feedback` reads last frame's), from `max(0, t − warmup)`
up to the still's time `t`; then `effect()` reads the memory just written.
`memory_meta.x` counts updates since the clear (0 on the first). `--warmup` sets the
seconds (default 2). An effect without `update` renders exactly as before: `state.dt`
0, no memory bound (binding 8 a 1×1 zero texture). A descriptor's `"memory": {"steps",
"scale"}` (K13) runs like the engine: the memory is the canvas at `scale` (a whole number
of texels, so `layer_box` may pass 1 by under a texel), `memory_meta.w` its scale code,
and each frame runs `steps` updates back to back, each draw's instance = the steps after
it (`feedback_age()` counts steps).

Slots (shader-memory K12): an effect whose body defines `fn tick(i: u32)` gets
`effect_tick.wgsl` appended and a `fs_tick` pipeline into a 64×1 `rgba32float` pair
(binding 10). It is simulated like a memory (from 0, `--warmup` s at 1/60 s): each frame
one tick, before the updates (reading last frame's slots and memory), then the updates
and `effect()` read this frame's slots. `memory_meta.y` = `slots_age()`, the ticks
before this one since the clear.

Bakes (shader-memory P1): an effect whose body defines `fn prepare(uv)` gets
`effect_prepare.wgsl` appended and a third pipeline (`fs_prepare` into an `rgba16float`
texture). It is baked once per effect and surface over the whole canvas (`layer_box` =
the canvas, dials 0: a bake can't read them), its mips made with the engine's own pass
(`prepare_mips.wgsl`), and bound at binding 9 with `memory_meta.z` bit 4 for
`sample_prepared`. An effect without `prepare` binds the 1×1 zero texture as before.

Blurred reads: an effect calling `sample_image_blur` gets the engine's soft image
(binding 14): its frame as `sample_image` returns it, copied canvas-sized each frame by
`effect_soften.wgsl` (or what its own `fn blur_source` returns), with the engine's
mips (8 levels at most). One calling
`sample_feedback_blur` gets mips on its memory pair, remade after every update step.
Binding 15 is the engine's blue-noise tile (`blue_noise`).

    uv run scripts/fx_still.py sheet gradientMap inkLines --frames a.png b.png --out /tmp/x
    uv run scripts/fx_still.py sheet inkLines --frames a.png --set radius=3 --set mode=1
    uv run scripts/fx_still.py preview gradientMap --frames a.png     # writes its preview.jpg
    uv run scripts/fx_still.py check --pairs a0.png,a1.png b0.png,b1.png     # every effect, numbers only
    uv run scripts/fx_still.py sheet surfaceWarp --frames a.png --show projects/fey   # with the wall's surface reads
    uv run scripts/fx_still.py sheet lightTrails --frames a.png --warmup 4    # a memory effect, 4 s simulated first

`sheet` writes one image per effect, the source frame first. `check` prints each
effect's numbers: `lit` (% of pixels giving light), `floor` (brightest output on an
all-black clip: must be 0), `boil` (frame-to-frame change against the source's:
below 1 calms a flickery clip, above 1 amplifies it; includes real motion), `noise` (the
same ratio against the frame plus pixel noise, no motion: pure sensitivity to boil), `H` (entropy of the output
luma in bits, source in brackets).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import wgpu
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
LIB = REPO / "library" / "effects"
SHADERS = REPO / "render-core" / "src" / "shaders"
CATALOG = REPO / "library" / "conditioning_maps.json"
CANVAS = (1376, 768)
STATE_BYTES = 112  # FrameState: mirror of render-core/src/gpu.rs FrameStateGpu (source of truth)
LAYER_BYTES = 512  # LayerParams: mirror of render-core/src/gpu.rs LayerParamsGpu (source of truth)
MEMORY_DT = 1 / 60          # K11: offscreen tools step memory at a fixed 60 fps
MEMORY_DT_MAX = 1 / 15      # K8: the engine clamps state.dt here
MEMORY_BOUND = 1            # memory_meta.z bit: sample_feedback reads binding 8
PREPARED_BOUND = 4          # memory_meta.z bit: sample_prepared reads binding 9 (P1)
NO_MEMORY = (0, 0, 0, 0)
FULL_BOX = (0.0, 0.0, 1.0, 1.0)
MEMORY_SCALES = {1: 0, 0.5: 1, 0.25: 2}  # K13: descriptor scale → memory_meta.w scale code
WALL_DEFAULT = (0.18, 2.5, 1.2, 0.0)  # (wall_luma, albedo_max, reflectance_contrast, _): FrameStateGpu::zeroed


def hex_color(s: str) -> tuple[float, float, float, float]:
    """Raw byte/255 with no sRGB decode, the same as the engine's `parse_color_value`."""
    s = s.lstrip("#")
    return (int(s[0:2], 16) / 255, int(s[2:4], 16) / 255, int(s[4:6], 16) / 255, 1.0)


def catalog() -> list[dict]:
    """The conditioning catalog (`library/conditioning_maps.json`): one array layer per index."""
    return json.loads(CATALOG.read_text())


def strip_comments(wgsl: str) -> str:
    """WGSL without its comments (`//` lines, nested `/* */` blocks)."""
    out, i, depth, n = [], 0, 0, len(wgsl)
    while i < n:
        two = wgsl[i:i + 2]
        if two == "/*":
            depth, i = depth + 1, i + 2
        elif two == "*/" and depth:
            depth, i = depth - 1, i + 2
        elif depth:
            i += 1
        elif two == "//":
            j = wgsl.find("\n", i)
            i = n if j < 0 else j
        else:
            out.append(wgsl[i])
            i += 1
    return "".join(out)


_UPDATE_FN = re.compile(r"\bfn\s+update\s*\(")
_TICK_FN = re.compile(r"\bfn\s+tick\s*\(")
SLOT_COUNT = 64  # K12: slots per layer, a 64×1 rgba32float texture
_PREPARE_FN = re.compile(r"\bfn\s+prepare\s*\(")
_BLUR_SOURCE_FN = re.compile(r"\bfn\s+blur_source\s*\(")


def defines_update(body: str) -> bool:
    """Does an effect body define the memory's writer, `fn update(uv)` (K1, K3)?"""
    return bool(_UPDATE_FN.search(strip_comments(body)))


def defines_tick(body: str) -> bool:
    """Does an effect body define the slots' writer, `fn tick(i)` (K12)?"""
    return bool(_TICK_FN.search(strip_comments(body)))
def defines_prepare(body: str) -> bool:
    """Does an effect body define the bake's writer, `fn prepare(uv)` (P1)?"""
    return bool(_PREPARE_FN.search(strip_comments(body)))


def defines_blur_source(body: str) -> bool:
    """Does an effect body define the soft image's writer, `fn blur_source(uv)`?"""
    return bool(_BLUR_SOURCE_FN.search(strip_comments(body)))


_IMPORT = re.compile(r"^[ \t]*#import[ \t]+([A-Za-z0-9_]+)[ \t]*;?[ \t]*(//[^\n]*)?$", re.M)
FRAME_MIP_LEVELS = 8  # `mips.rs`: most levels a per-frame chain keeps


def frame_mip_levels(w: int, h: int) -> int:
    return min(max(w, h, 1).bit_length(), FRAME_MIP_LEVELS)


def resolve_imports(body: str) -> tuple[str, list[str]]:
    """`effect_shader.rs::resolve_imports`: the body with each `#import <module>` line
    blanked (line numbers hold) and the modules to append, each once, a module's own
    imports after it. A line naming no module stays, and fails to compile on itself."""
    names: list[str] = []

    def blank(text: str) -> str:
        def one(m: re.Match) -> str:
            if not (SHADERS / "modules" / f"{m.group(1)}.wgsl").exists():
                return m.group(0)
            if m.group(1) not in names:
                names.append(m.group(1))
            return ""
        return _IMPORT.sub(one, text)

    body = blank(body)
    sources, k = [], 0
    while k < len(names):
        sources.append(blank((SHADERS / "modules" / f"{names[k]}.wgsl").read_text()))
        k += 1
    return body, sources


def reads(body: str, fn: str) -> bool:
    """Does the body call `fn(` (comments aside)? `effects.rs::SoftReads`."""
    return bool(re.search(rf"(?<![A-Za-z0-9_]){fn}\s*\(", strip_comments(body)))


def compose_shader(body: str) -> str:
    """The engine's composition (`gpu/effect_shader.rs::full_prelude` + `parse_effect`): the
    catalog's `MAP_*` constants, the prelude, the wall model, then the body and main, plus
    `effect_update.wgsl` (the `fs_update` entry) when the body defines `fn update`, and
    `effect_tick.wgsl` (`fs_tick`) when it defines `fn tick`, and `effect_prepare.wgsl`
    (`fs_prepare`) when it defines `fn prepare`. The modules a body `#import`s go right
    after main (`resolve_imports`)."""
    consts = "".join(f"const MAP_{m['id'].upper()}: u32 = {m['index']}u;\n" for m in catalog())
    # A bit per show-filled slot, as `surface.rs::map_constants_wgsl` writes it.
    show_slots = sum(1 << m["index"] for m in catalog() if m.get("source") == "show" and m["index"] < 32)
    consts += f"const MAP_SHOW_SLOTS: u32 = {show_slots}u;\n"
    prelude = f"{consts}\n{(SHADERS / 'effect_prelude.wgsl').read_text()}\n{(SHADERS / 'wall_model.wgsl').read_text()}"
    body, modules = resolve_imports(body)
    src = "\n".join([prelude, body, (SHADERS / "effect_main.wgsl").read_text(), *modules])
    if defines_update(body):
        src = f"{src}\n{(SHADERS / 'effect_update.wgsl').read_text()}"
    if defines_tick(body):
        src = f"{src}\n{(SHADERS / 'effect_tick.wgsl').read_text()}"
    if defines_prepare(body):
        src = f"{src}\n{(SHADERS / 'effect_prepare.wgsl').read_text()}"
    if defines_blur_source(body):
        src = f"{src}\n{(SHADERS / 'effect_blur_source.wgsl').read_text()}"
    return src


def memory_shape(desc: dict) -> tuple[int, int]:
    """A descriptor's `"memory"` block (K13) as (steps, scale code); (1, 0) without one.
    The engine refuses what K7 refuses (`steps × scale² ≤ 1`); so does this."""
    m = desc.get("memory") or {}
    steps, code = int(m.get("steps", 1)), MEMORY_SCALES.get(m.get("scale", 1))
    if code is None or not 1 <= steps <= 4 or steps > 4 ** code:
        raise SystemExit(f"{desc.get('name', '?')}: \"memory\" {m} is outside K13/K7 (steps 1–4, scale 1|0.5|0.25, "
                         "steps × scale² ≤ 1)")
    return steps, code


def layout_entries() -> list[dict]:
    """Group 0 as the engine binds it (`create_layer_bind_group_layout`); 7 unused."""
    vis = wgpu.ShaderStage.FRAGMENT
    tex = {"sample_type": "float"}
    arr = {"sample_type": "float", "view_dimension": "2d-array"}
    return [
        {"binding": 0, "visibility": vis, "texture": arr},
        {"binding": 1, "visibility": vis, "sampler": {"type": "filtering"}},
        {"binding": 2, "visibility": vis, "buffer": {"type": "uniform"}},
        {"binding": 3, "visibility": vis, "buffer": {"type": "uniform"}},
        {"binding": 4, "visibility": vis, "texture": tex},
        {"binding": 5, "visibility": vis, "sampler": {"type": "filtering"}},
        {"binding": 6, "visibility": vis, "texture": tex},
        {"binding": 7, "visibility": vis, "texture": tex},   # image_seam_tex: a seamless loop's start (unused here)
        {"binding": 16, "visibility": vis, "texture": tex},  # image_from_seam_tex: the same for 6
        {"binding": 8, "visibility": vis, "texture": tex},   # feedback_tex: the layer's memory
        {"binding": 9, "visibility": vis, "texture": tex},   # prepared_tex: the layer's bake (P1)
        {"binding": 10, "visibility": vis, "texture": {"sample_type": "unfilterable-float"}},  # slots_tex (K12)
        {"binding": 11, "visibility": vis, "texture": arr},  # surface_tex: the wall bundle
        {"binding": 12, "visibility": vis, "texture": arr},  # conditioning_tex
        {"binding": 13, "visibility": vis, "texture": arr},  # sdf_atlas
        {"binding": 14, "visibility": vis, "texture": tex},  # image_soft_tex: `sample_image_blur`
        {"binding": 15, "visibility": vis, "texture": tex},  # noise_tex: `blue_noise`
    ]


def dial_values(desc: dict, overrides: dict | None, name: str = "") -> tuple[list, list]:
    """A descriptor's dials into the 32 float + 4 colour slots."""
    floats, colors = [], []
    for inp in desc["inputs"]:
        val = (overrides or {}).get(inp["name"], inp.get("default"))
        if inp["type"] == "float":
            floats.append(float(val))
        elif inp["type"] == "color":
            colors.append(hex_color(val))
    if len(floats) > 32 or len(colors) > 4:
        raise SystemExit(f"{name}: {len(floats)} floats / {len(colors)} colours; the engine has 32 / 4 slots")
    return floats + [0.0] * (32 - len(floats)), colors + [(0.0, 0.0, 0.0, 1.0)] * (4 - len(colors))


def integrals(desc: dict, floats: list, t: float, bpm: float) -> list:
    """`i_param`'s 32 slots (shader-memory D1) by the closed form value × clock: a still's
    dials are constant, so it is what the engine's integral reaches at time `t`."""
    out = [0.0] * 32
    scalars = [i for i in desc["inputs"] if i["type"] == "float"]
    for k, inp in enumerate(scalars):
        how = inp.get("integrate")
        if not how:
            continue
        how = how if isinstance(how, dict) else {}
        clock = t * bpm / 240 if how.get("clock") == "bars" else t
        v = floats[k] * clock
        out[k] = v % how["wrap"] if how.get("wrap") else v
    return out


def contain_box(iw: int, ih: int, w: int, h: int, flip: bool = False) -> tuple:
    """Contain-fit, the engine's default placement; a flipped clip's box has its min edge past its max."""
    s = min(w / iw, h / ih)
    bw, bh = iw * s / w, ih * s / h
    box = (0.5 - bw / 2, 0.5 - bh / 2, 0.5 + bw / 2, 0.5 + bh / 2)
    return (box[2], box[1], box[0], box[3]) if flip else box


def pack_state(t: float, bpm: float, audio: tuple, depth_bound: float, w: int, h: int,
               flags: tuple = (0, 0, 0, 0), wall: tuple = WALL_DEFAULT, dt: float = 0.0) -> bytes:
    """`FrameState` (112 bytes): time, phases, bpm, audio, depth_bound, dt, resolution,
    surface_flags (conditioning bits, dark bound, bundle loaded, 0), wall, beats."""
    beat = (t * bpm / 60) % 1
    bar = (t * bpm / 240) % 1
    b = struct.pack("<12f4f4I4f4f", t, bar, beat, bpm, *audio, depth_bound, dt, w, h, 0.0, 0.0, *flags, *wall, t * bpm / 60, 0.0, 0.0, 0.0)
    assert len(b) == STATE_BYTES
    return b


# `LayerParams.bypass`: 1 − the strength slider (`--strength`); 0 = the effect at full.
DRY = 0.0


def pack_layer(floats: list, colors: list, box: tuple, seed: float = 0.5, sdf: tuple = (0.0,) * 4,
               integ: list | None = None, memory: tuple = NO_MEMORY,
               layer_box: tuple = FULL_BOX) -> bytes:
    """`LayerParams` (512 bytes) for one full-canvas region with its image bound and no fades.
    `sdf` zeros = no shape landed, so `region_sdf` reads +1 (deep inside). `integ` = the
    integrated dials (`i_param`, D1: `integrals`). `layer_box` is the whole canvas
    (the memory covers it, K4; at reduced scale a whole number of texels, so it may pass
    1); `memory` = `memory_meta` (the age the frame's last update sees, 0, flags, scale
    code), zeros when the effect has none."""
    b = struct.pack(
        "<4I2f2f4f32f16f4f4f4f4f4f4f4f32f4f4I", 0, 0, 0, 1, seed, 1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0,
        *floats, *[v for c in colors for v in c], *box,
        1.0, 0.0, 1.0 / (box[2] - box[0]), 1.0 / (box[3] - box[1]),  # image_meta
        0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0,  # image_from_box / _meta: unbound
        0.0, 0.0, 0.0, 0.0,  # fade
        *sdf,
        DRY, 0.0, 0.0, 0.0,  # bypass (the dry amount, `--strength`) + pad
        *(integ or [0.0] * 32),
        *layer_box, *memory)
    assert len(b) == LAYER_BYTES
    return b


# ── The surface bake, in numpy (render-core/src/surface.rs) ──────────────────

def _lin(rgb8: np.ndarray) -> np.ndarray:
    c = rgb8.astype(np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _luma(c: np.ndarray) -> np.ndarray:
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def _open(path: Path, size: tuple[int, int], mode: str) -> np.ndarray:
    """RGBA8 / L8 at `size` (a triangle filter, like `open_rgba`); 16-bit greys scale to 8 bits."""
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I"):
        im = Image.fromarray((np.asarray(im, dtype=np.float32) / 257).round().clip(0, 255).astype(np.uint8))
    im = im.convert(mode)
    if im.size != size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im)


def _open_depth(path: Path, size: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    unit = (arr / (255.0 if arr.dtype == np.uint8 else 65535.0)).astype(np.float32)
    if unit.shape[::-1] != size:
        unit = np.asarray(Image.fromarray(unit, mode="F").resize(size, Image.BILINEAR))
    return unit


def _downsample(a: np.ndarray) -> np.ndarray:
    """Halve with the binomial [1 3 3 1]/8 kernel, edges clamped (`surface.rs::downsample`)."""
    k = (0.125, 0.375, 0.375, 0.125)
    h, w = a.shape[:2]
    ow, oh = max(w // 2, 1), max(h // 2, 1)
    xs, ys = np.arange(ow), np.arange(oh)
    tmp = sum(wk * a[:, np.clip(2 * xs - 1 + i, 0, w - 1)] for i, wk in enumerate(k))
    return sum(wk * tmp[np.clip(2 * ys - 1 + i, 0, h - 1)] for i, wk in enumerate(k))


def mip_chain(base: np.ndarray) -> list[np.ndarray]:
    """`base` (h×w×4 float) and its full chain down to 1×1."""
    h, w = base.shape[:2]
    out = [base]
    for _ in range(max(w, h).bit_length() - 1):
        out.append(_downsample(out[-1]))
    return out


COVERAGE_GRID = 128  # render-core/src/pack.rs


def _wall_luma(luma: np.ndarray, union: np.ndarray) -> float:
    """`gpu::wall_luma`, point for point: the lit crop's linear luma at the pack's
    COVERAGE_GRID² coverage points, weighted by the region union there (`add_coverage`);
    without any region, `mean_linear_luma`'s strided mean of the whole frame."""
    h, w = luma.shape
    n = COVERAGE_GRID
    i = np.arange(n * n)
    ys, xs = (i // n) * h // n, (i % n) * w // n
    c = union[ys, xs].astype(np.float64)
    if c.sum() > 0:
        return float((c * luma[ys, xs]).sum() / c.sum())
    flat = luma.reshape(-1)
    return float(flat[::max(flat.size // 4096, 1)].mean())


def bake_bundle(lit: Path | None, dark: Path | None, depth: Path | None, masks: list[Path],
                size: tuple[int, int]) -> tuple[dict[int, np.ndarray], dict]:
    """The wall bundle's three layers (h×w×4 float, level 0) and its flags, as
    `surface.rs::bake_bundle`: 0 = the lit crop, 1 = the dark photo level-matched to it,
    both linear and weighted (v·w, w); 2 = (depth, gxx−gyy, 2gxy, gxx+gyy) of log luma."""
    w, h = size
    lit_lin = _lin(_open(lit, size, "RGB")) if lit else np.zeros((h, w, 3), np.float32)
    dark_lin = None
    if dark and lit:
        d = _lin(_open(dark, size, "RGB"))
        level = float(np.clip(_luma(lit_lin).mean() / max(float(_luma(d).mean()), 1e-4), 0.25, 32.0))
        dark_lin = d * level
    dep = _open_depth(depth, size) if depth else None
    union = np.zeros((h, w), np.float32)
    for m in masks:
        union = np.maximum(union, _open(m, size, "L").astype(np.float32) / 255)
    wt = (0.02 + 0.98 * union)[..., None]
    log_l = np.log(_luma(lit_lin) + 1e-3)
    xs, ys = np.arange(w), np.arange(h)
    gx = (log_l[:, np.minimum(xs + 1, w - 1)] - log_l[:, np.maximum(xs - 1, 0)]) * 0.5
    gy = (log_l[np.minimum(ys + 1, h - 1)] - log_l[np.maximum(ys - 1, 0)]) * 0.5
    geo = np.stack([dep if dep is not None else np.zeros((h, w), np.float32),
                    gx * gx - gy * gy, 2 * gx * gy, gx * gx + gy * gy], axis=-1)
    layers = {
        0: np.concatenate([lit_lin * wt, wt], axis=-1),
        1: np.concatenate([(dark_lin if dark_lin is not None else lit_lin) * wt, wt], axis=-1),
        2: geo,
    }
    wall_luma = _wall_luma(_luma(lit_lin), union)
    flags = {"loaded": lit is not None, "dark": dark_lin is not None, "depth": dep is not None,
             "wall_luma": wall_luma if lit else 0.18}
    return layers, flags


def show_pack(show_dir: Path) -> Path:
    """The pack a show's scene.json plays."""
    return show_dir / json.loads((show_dir / "scene.json").read_text())["pack"]


class EffectPipe:
    """An effect's pipelines from one module: `fs_main` into the canvas, `fs_update`
    into its memory when the body defines `fn update` (else `update` is None),
    `fs_tick` into its slots when it defines `fn tick` (else `tick` is None), and
    `fs_prepare` into its bake when it defines `fn prepare` (else `prepare` is None)."""

    def __init__(self, draw, update=None, tick=None, prepare=None, soft_image=False, soft_memory=False, soften=None):
        self.draw, self.update, self.tick, self.prepare = draw, update, tick, prepare
        # The body calls `sample_image_blur` / `sample_feedback_blur`.
        self.soft_image, self.soft_memory = soft_image, soft_memory
        # `fs_soften` of a body with its own `fn blur_source` (else None: the engine's copy).
        self.soften = soften

    @property
    def keeps_state(self) -> bool:
        """A memory or slots: simulated from 0, frame by frame (K11)."""
        return self.update is not None or self.tick is not None


class Renderer:
    def __init__(self, canvas=CANVAS):
        self.w, self.h = canvas
        self.device = wgpu.gpu.request_adapter_sync(power_preference="high-performance").request_device_sync()
        d = self.device
        self.target = d.create_texture(
            size=(self.w, self.h, 1), format="rgba16float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        self.mask = d.create_texture(
            size=(1, 1, 1), format="r8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        d.queue.write_texture({"texture": self.mask}, b"\xff", {"bytes_per_row": 1}, (1, 1, 1))
        clamp = {"address_mode_u": "clamp-to-edge", "address_mode_v": "clamp-to-edge"}
        self.mask_sampler = d.create_sampler(mag_filter="linear", min_filter="linear", **clamp)
        # binding 5: trilinear, as the engine (the surface textures are mipped)
        self.sampler = d.create_sampler(mag_filter="linear", min_filter="linear", mipmap_filter="linear", **clamp)
        self.state = d.create_buffer(size=STATE_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.layer = d.create_buffer(size=LAYER_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bgl = d.create_bind_group_layout(entries=layout_entries())
        self.pipeline_layout = d.create_pipeline_layout(bind_group_layouts=[self.bgl])
        self.pipelines: dict[str, EffectPipe] = {}
        # binding 8 without a memory: 1×1 zero (a new texture reads 0)
        self.no_memory = d.create_texture(size=(1, 1, 1), format="rgba16float",
                                          usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        # bindings 9 (bake) and 10 (slots) without one: 1×1 zero, as the engine's dummies
        self.no_prepared = d.create_texture(size=(1, 1, 1), format="rgba16float",
                                            usage=wgpu.TextureUsage.TEXTURE_BINDING)
        self.no_slots = d.create_texture(size=(1, 1, 1), format="rgba32float",
                                         usage=wgpu.TextureUsage.TEXTURE_BINDING)
        # binding 15: the engine's blue-noise tile
        self.noise = d.create_texture(size=(64, 64, 1), format="rgba8unorm",
                                      usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        d.queue.write_texture({"texture": self.noise}, (SHADERS / "blue_noise_64.rgba8").read_bytes(),
                              {"bytes_per_row": 64 * 4}, (64, 64, 1))
        # binding 14: the current effect's soft image, remade once per frame (`write_uniforms`
        # marks it stale, the frame's first `bind_entries` remakes it); `use_bake` sets
        # whether the effect asks for one, and whether its memory keeps mips.
        self.soft_image = self.soft_memory = False
        self.soft = self.soft_pipe = None
        self.soft_fresh = True
        self.warmup = 2.0  # seconds of memory simulated before a still (`--warmup`)
        self.bake = None   # the current effect's bake (binding 9), `use_bake`
        self.bakes: dict[int, object] = {}  # id(pipe) → its bake on the current surface
        self.memory_clear()
        self.cond_layers = max(m["index"] for m in catalog()) + 1
        self.clear_surface()

    # ── surface textures (bindings 11–13) ────────────────────────────────────

    def _array(self, fmt: str, size: tuple[int, int], n_layers: int, layers: dict[int, np.ndarray] | None = None):
        """A 2d-array texture with a full mip chain per given layer (h×w×4 float, level 0);
        layers not given read 0. `layers=None`: 1×1, one mip, all zero."""
        w, h = size if layers else (1, 1)
        mips = max(w, h).bit_length() if layers else 1
        tex = self.device.create_texture(size=(w, h, n_layers), format=fmt, mip_level_count=mips,
                                         usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        for i, base in (layers or {}).items():
            for m, lv in enumerate(mip_chain(base)):
                if fmt == "rgba8unorm":
                    data, bpt = (lv * 255).round().clip(0, 255).astype(np.uint8), 4
                else:
                    data, bpt = lv.astype(np.float16), 2 * lv.shape[-1]
                lh, lw = lv.shape[:2]
                self.device.queue.write_texture(
                    {"texture": tex, "mip_level": m, "origin": (0, 0, i)}, np.ascontiguousarray(data).tobytes(),
                    {"bytes_per_row": lw * bpt, "rows_per_image": lh}, (lw, lh, 1))
        return tex

    def clear_surface(self):
        """No surface: zero dummies, flags 0 (every surface read returns its "absent" value)."""
        self.bakes = {}  # a bake reads the wall
        self.surface_tex = self._array("rgba16float", (1, 1), 3)
        self.cond_tex = self._array("rgba8unorm", (1, 1), self.cond_layers)
        self.sdf_tex = self._array("r16float", (1, 1), 1)
        self.depth_bound = 0.0
        self.flags = (0, 0, 0, 0)
        self.wall = WALL_DEFAULT

    def set_depth(self, path: Path | None):
        """Only a depth map (`surface_depth` / `sample_depth`, `depth_bound()`): the photo
        layers read 0. `None` clears the surface."""
        self.clear_surface()
        if path:
            size = (self.w, self.h)
            geo = np.zeros((self.h, self.w, 4), np.float32)
            geo[..., 0] = _open_depth(path, size)
            self.surface_tex = self._array("rgba16float", size, 3, {2: geo})
            self.depth_bound = 1.0

    def set_surface(self, pack_dir: Path, show_dir: Path | None = None):
        """Bake a pack's wall bundle at this canvas and, when `show_dir/conditioning/maps.json`
        names that pack, load its conditioning maps; the show's `wall_model.json` calibration
        sets `surface_albedo`'s dials."""
        self.clear_surface()
        pack_dir = Path(pack_dir)
        man = json.loads((pack_dir / "pack.json").read_text())

        def file(rel):
            return pack_dir / rel if rel and (pack_dir / rel).is_file() else None
        lit = file(man.get("surface_lit")) or file(man.get("surface"))
        dark = file(man.get("surface")) if file(man.get("surface_lit")) else None
        depth = file("depth.png")
        masks = [pack_dir / r["mask"] for r in (man.get("regions") or man.get("layers") or [])]
        size = (self.w, self.h)
        layers, f = bake_bundle(lit, dark, depth, masks, size)
        self.surface_tex = self._array("rgba16float", size, 3, layers)
        bits, cond = 0, {}
        if show_dir:
            show_dir = Path(show_dir)
            index = show_dir / "conditioning" / "maps.json"
            if index.is_file():
                idx = json.loads(index.read_text())
                if (show_dir / idx["pack"]).resolve() == pack_dir.resolve():
                    by_id = {m["id"]: m for m in catalog() if not m.get("retired")}
                    for mid in idx["maps"]:
                        png = show_dir / "conditioning" / f"{mid}.png"
                        if mid in by_id and png.is_file():
                            cond[by_id[mid]["index"]] = _open(png, size, "RGBA").astype(np.float32) / 255
                            bits |= 1 << by_id[mid]["index"] if by_id[mid]["index"] < 32 else 0
                else:
                    print(f"{index} names pack {idx['pack']!r}, not {pack_dir}: no conditioning maps", file=sys.stderr)
            if cond:
                self.cond_tex = self._array("rgba8unorm", size, self.cond_layers, cond)
            cal = show_dir / "wall_model.json"
            cal = json.loads(cal.read_text()).get("calibration", {}) if cal.is_file() else {}
        else:
            cal = {}
        self.depth_bound = 1.0 if f["depth"] else 0.0
        self.flags = (bits, int(f["dark"]), int(f["loaded"]), 0)
        self.wall = (max(f["wall_luma"], 1e-3), float(cal.get("albedo_max", 2.5)),
                     float(cal.get("reflectance_contrast", 1.2)), 0.0)
        print(f"surface: {pack_dir} (lit {bool(lit)}, dark {f['dark']}, depth {f['depth']}, "
              f"wall_luma {self.wall[0]:.3f}, {len(cond)} conditioning maps)", file=sys.stderr)

    def surface_from_args(self, show: Path | None, pack: Path | None):
        """The CLIs' `--show` / `--pack`."""
        if show or pack:
            self.set_surface(pack or show_pack(show), show)

    # ── one pass ─────────────────────────────────────────────────────────────

    def bind_entries(self, image, image_from=None, feedback=None, slots=None) -> list[dict]:
        """Group 0's resources, `layout_entries()` order. `feedback`: the memory texture
        binding 8 reads, `slots` the slots texture binding 10 reads (default the zero
        dummies). The frame's first call remakes the soft image when the effect reads one."""
        if self.soft_image and not self.soft_fresh:
            self.soft_fresh = True
            self.soft = None  # its own writer binds the dummy
            self.soft = self._soften(image, image_from)
        return [
            {"binding": 0, "resource": self.mask.create_view(dimension="2d-array")},
            {"binding": 1, "resource": self.mask_sampler},
            {"binding": 2, "resource": {"buffer": self.state}},
            {"binding": 3, "resource": {"buffer": self.layer}},
            {"binding": 4, "resource": image.create_view()},
            {"binding": 5, "resource": self.sampler},
            {"binding": 6, "resource": (image_from or image).create_view()},
            # A seamless loop's second picture: `LayerParams.seam` stays 0 here, so never read.
            {"binding": 7, "resource": self.no_prepared.create_view()},
            {"binding": 16, "resource": self.no_prepared.create_view()},
            {"binding": 8, "resource": (feedback or self.no_memory).create_view()},
            {"binding": 9, "resource": (self.bake or self.no_prepared).create_view()},
            {"binding": 10, "resource": (slots or self.no_slots).create_view()},
            {"binding": 11, "resource": self.surface_tex.create_view(dimension="2d-array")},
            {"binding": 12, "resource": self.cond_tex.create_view(dimension="2d-array")},
            {"binding": 13, "resource": self.sdf_tex.create_view(dimension="2d-array")},
            {"binding": 14, "resource": (self.soft or self.no_prepared).create_view()},
            {"binding": 15, "resource": self.noise.create_view()},
        ]

    def _soften(self, image, image_from=None):
        """The engine's soft image (`PassPlan::encode_soft`): `fs_soften` (the prelude's
        `sample_image`, or the effect's own `blur_source`, with the uniforms
        `write_uniforms` just wrote) over the canvas into level 0 of a mipped texture,
        then the mips."""
        d = self.device
        if not hasattr(self, "_soften_pipe"):
            stub = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return vec4<f32>(0.0); }"
            mod = d.create_shader_module(code=compose_shader(stub) + "\n" + (SHADERS / "effect_soften.wgsl").read_text())
            self._soften_pipe = d.create_render_pipeline(
                layout=self.pipeline_layout,
                vertex={"module": mod, "entry_point": "vs_main"},
                fragment={"module": mod, "entry_point": "fs_soften", "targets": [{"format": "rgba16float"}]},
                primitive={"topology": "triangle-list"})
            self._soft_tex = d.create_texture(
                size=(self.w, self.h, 1), format="rgba16float", mip_level_count=frame_mip_levels(self.w, self.h),
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        bg = d.create_bind_group(layout=self.bgl, entries=self.bind_entries(image, image_from))
        enc = d.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": self._soft_tex.create_view(base_mip_level=0, mip_level_count=1),
            "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])
        rp.set_pipeline(self.soft_pipe or self._soften_pipe)
        rp.set_bind_group(0, bg)
        rp.draw(3)
        rp.end()
        self._encode_mips(enc, self._soft_tex)
        d.queue.submit([enc.finish()])
        return self._soft_tex

    def _encode_mips(self, enc, tex):
        """Levels 1.. of `tex` from its level 0, with the engine's own pass (`prepare_mips.wgsl`)."""
        d = self.device
        if not hasattr(self, "_mips"):
            mod = d.create_shader_module(code=(SHADERS / "fullscreen_vs.wgsl").read_text() + "\n"
                                         + (SHADERS / "prepare_mips.wgsl").read_text())
            bgl = d.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "float"}},
                {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT, "sampler": {"type": "filtering"}}])
            self._mips = (bgl, d.create_render_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[bgl]),
                vertex={"module": mod, "entry_point": "vs_main"},
                fragment={"module": mod, "entry_point": "fs_main", "targets": [{"format": "rgba16float"}]},
                primitive={"topology": "triangle-list"}))
        bgl, pipeline = self._mips
        for level in range(1, tex.mip_level_count):
            src = d.create_bind_group(layout=bgl, entries=[
                {"binding": 0, "resource": tex.create_view(base_mip_level=level - 1, mip_level_count=1)},
                {"binding": 1, "resource": self.mask_sampler}])  # linear, clamped
            rp = enc.begin_render_pass(color_attachments=[{
                "view": tex.create_view(base_mip_level=level, mip_level_count=1),
                "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])
            rp.set_pipeline(pipeline)
            rp.set_bind_group(0, src)
            rp.draw(3)
            rp.end()

    def make_pipeline(self, body: str) -> EffectPipe:
        d = self.device
        mod = d.create_shader_module(code=compose_shader(body))

        def entry(vs: str, fs: str, fmt: str = "rgba16float"):
            return d.create_render_pipeline(
                layout=self.pipeline_layout,
                vertex={"module": mod, "entry_point": vs},
                fragment={"module": mod, "entry_point": fs, "targets": [{"format": fmt}]},
                primitive={"topology": "triangle-list"},
            )
        # `vs_update` hands the draw's instance (steps still to run this frame, K13) on
        return EffectPipe(entry("vs_main", "fs_main"),
                          entry("vs_update", "fs_update") if defines_update(body) else None,
                          entry("vs_tick", "fs_tick", "rgba32float") if defines_tick(body) else None,
                          entry("vs_main", "fs_prepare") if defines_prepare(body) else None,
                          soft_image=reads(body, "sample_image_blur"), soft_memory=reads(body, "sample_feedback_blur"),
                          soften=entry("vs_main", "fs_soften") if defines_blur_source(body) else None)

    def pipeline(self, name: str) -> EffectPipe:
        if name not in self.pipelines:
            self.pipelines[name] = self.make_pipeline((LIB / name / "shader.wgsl").read_text())
        return self.pipelines[name]

    def _pass(self, pipeline, entries: list[dict], target, instance: int = 0):
        """Encode and submit one fullscreen pass into `target`, cleared first. `instance`:
        the draw's first instance (a memory step's `_memory_back`, K13)."""
        d = self.device
        bg = d.create_bind_group(layout=self.bgl, entries=entries)
        enc = d.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": target.create_view(base_mip_level=0, mip_level_count=1),
            "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, bg)
        rp.draw(3, 1, 0, instance)
        rp.end()
        if target.mip_level_count > 1:  # a memory with `sample_feedback_blur`: its mips follow each step
            self._encode_mips(enc, target)
        d.queue.submit([enc.finish()])

    def draw(self, pipe: EffectPipe, entries: list[dict], target=None) -> np.ndarray:
        """`effect()` into `target` (default the canvas target); its linear float output, h×w×4."""
        d = self.device
        target = target or self.target
        self._pass(pipe.draw, entries, target)
        data = d.queue.read_texture({"texture": target}, {"bytes_per_row": self.w * 8, "rows_per_image": self.h},
                                    (self.w, self.h, 1))
        return np.frombuffer(data, dtype=np.float16).reshape(self.h, self.w, 4).astype(np.float32)

    def write_uniforms(self, desc: dict, overrides: dict | None, t: float, bpm: float, audio: tuple,
                       iw: int, ih: int, flip: bool = False, seed: float = 0.5, name: str = "",
                       dt: float = 0.0, memory: tuple = NO_MEMORY, layer_box: tuple = FULL_BOX):
        floats, colors = dial_values(desc, overrides, name)
        self.soft_fresh = False  # a new frame: the soft image is remade on its first pass
        if self.bake is not None:
            memory = (memory[0], memory[1], memory[2] | PREPARED_BOUND, memory[3])
        q = self.device.queue
        q.write_buffer(self.state, 0, pack_state(t, bpm, audio, self.depth_bound, self.w, self.h, self.flags,
                                                 self.wall, dt))
        q.write_buffer(self.layer, 0, pack_layer(floats, colors, contain_box(iw, ih, self.w, self.h, flip), seed,
                                                 integ=integrals(desc, floats, t, bpm),
                                                 memory=memory, layer_box=layer_box))

    # ── bakes (shader-memory P1) ─────────────────────────────────────────────

    def use_bake(self, pipe: EffectPipe):
        """Bind `pipe`'s bake (binding 9) for the passes that follow: made once per effect
        and surface, as the engine shares one per (shader, box, surface). None without
        `fn prepare`. Also notes the effect's blurred reads (the soft image, the memory's
        mips), so call it before `memory_clear`."""
        self.soft_image, self.soft_memory, self.soft = pipe.soft_image, pipe.soft_memory, None
        self.soft_pipe = pipe.soften
        if pipe.prepare is None:
            self.bake = None
            return
        if id(pipe) not in self.bakes:
            self.bakes[id(pipe)] = self._bake(pipe)
        self.bake = self.bakes[id(pipe)]

    def _bake(self, pipe: EffectPipe):
        """`fs_prepare` over the whole canvas into a mipped `rgba16float` texture, dials 0
        (P1: a bake can't read them), then the engine's mips."""
        d = self.device
        mips = max(self.w, self.h).bit_length()
        tex = d.create_texture(size=(self.w, self.h, 1), format="rgba16float", mip_level_count=mips,
                               usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        q = d.queue
        q.write_buffer(self.state, 0, pack_state(0.0, 120.0, (0.0,) * 6, self.depth_bound, self.w, self.h,
                                                 self.flags, self.wall, 0.0))
        q.write_buffer(self.layer, 0, pack_layer([0.0] * 32, [(0.0, 0.0, 0.0, 0.0)] * 4, FULL_BOX))
        saved, self.bake, self.soft_fresh = self.bake, None, True  # a bake reads no image
        bg = d.create_bind_group(layout=self.bgl, entries=self.bind_entries(self.no_memory))
        self.bake = saved
        enc = d.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": tex.create_view(base_mip_level=0, mip_level_count=1),
            "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])
        rp.set_pipeline(pipe.prepare)
        rp.set_bind_group(0, bg)
        rp.draw(3)
        rp.end()
        self._encode_mips(enc, tex)
        q.submit([enc.finish()])
        return tex

    # ── memory (shader-memory K1, K2, K11) ───────────────────────────────────

    def memory_clear(self, desc: dict | None = None):
        """A fresh ping-pong pair over the whole canvas at the descriptor's scale (K13), all
        0. Like the engine's `memory_rect`, a whole number of texels: `layer_box` grows to
        cover them."""
        self.mem_steps, code = memory_shape(desc or {})
        div = 1 << code
        mw, mh = -(-self.w // div), -(-self.h // div)
        self.mem_code, self.mem_box = code, (0.0, 0.0, mw * div / self.w, mh * div / self.h)
        usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_SRC
        # `sample_feedback_blur`: the pair keeps mips, remade after each update (`_pass`)
        levels = frame_mip_levels(mw, mh) if self.soft_memory else 1
        self.memory = [self.device.create_texture(size=(mw, mh, 1), format="rgba16float", usage=usage,
                                                  mip_level_count=levels) for _ in range(2)]
        self.memory_cur = 0  # the texture holding the latest memory
        self.memory_age = 0  # updates since the clear
        # K12: the slots' pair, 0, and the ticks since the clear
        self.slots = [self.device.create_texture(size=(SLOT_COUNT, 1, 1), format="rgba32float", usage=usage)
                      for _ in range(2)]
        self.slots_cur = 0
        self.slots_age = 0

    def memory_frame(self, pipe: EffectPipe, desc: dict, overrides: dict | None, t: float, bpm: float,
                     audio: tuple, image, iw: int, ih: int, flip: bool = False, seed: float = 0.5,
                     name: str = "", dt: float = MEMORY_DT, draw: bool = True) -> np.ndarray | None:
        """One engine frame of a memory and/or slots effect: its tick (K12: last frame's
        slots and memory in, this frame's slots out), its `steps` updates (K13), each
        reading the memory the one before wrote and writing the other texture, then
        (`draw`) `effect()` reads the memory and slots just written."""
        dt = min(dt, MEMORY_DT_MAX)
        args = (desc, overrides, t, bpm, audio, iw, ih, flip, seed, name, dt)
        # One LayerParams per frame, as the engine: `memory_meta.x` = the age the last
        # update sees, an earlier step reads it minus its draw's instance; `.y` the age the
        # tick sees.
        mem = pipe.update is not None
        meta = ((self.memory_age + self.mem_steps - 1, self.slots_age, MEMORY_BOUND, self.mem_code) if mem
                else (0, self.slots_age, 0, 0))
        self.write_uniforms(*args, memory=meta, layer_box=self.mem_box if mem else FULL_BOX)
        feedback = self.memory[self.memory_cur] if mem else None
        if pipe.tick is not None:
            prev, nxt = self.slots[self.slots_cur], self.slots[1 - self.slots_cur]
            self._pass(pipe.tick, self.bind_entries(image, feedback=feedback, slots=prev), nxt)
            self.slots_cur = 1 - self.slots_cur
            self.slots_age += 1
        slots = self.slots[self.slots_cur] if pipe.tick is not None else None
        if mem:
            for k in range(self.mem_steps):
                prev, nxt = self.memory[self.memory_cur], self.memory[1 - self.memory_cur]
                self._pass(pipe.update, self.bind_entries(image, feedback=prev, slots=slots), nxt,
                           instance=self.mem_steps - 1 - k)
                self.memory_cur = 1 - self.memory_cur
            self.memory_age += self.mem_steps
            feedback = self.memory[self.memory_cur]
        if not draw:
            return None
        return self.draw(pipe, self.bind_entries(image, feedback=feedback, slots=slots))

    def render_memory(self, pipe: EffectPipe, desc: dict, overrides: dict | None, t: float, bpm: float,
                      audio: tuple, image, iw: int, ih: int, flip: bool = False, name: str = "") -> np.ndarray:
        """K11: clear, simulate `self.warmup` seconds at 1/60 s ending at `t` (from 0 when
        `t` is shorter), the last frame being the still."""
        self.memory_clear(desc)
        n = max(1, round(min(self.warmup, t) / MEMORY_DT))
        for k in range(n):
            tk = t - (n - 1 - k) * MEMORY_DT
            out = self.memory_frame(pipe, desc, overrides, tk, bpm, audio, image, iw, ih, flip,
                                    name=name, draw=k == n - 1)
        return out

    def texture(self, rgba: np.ndarray, tex=None):
        """An h×w×4 uint8 frame as the clip (`rgba8unorm-srgb`), written into `tex` when
        given (same size), else a new texture."""
        h, w = rgba.shape[:2]
        if tex is None:
            tex = self.device.create_texture(
                size=(w, h, 1), format="rgba8unorm-srgb",
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.device.queue.write_texture({"texture": tex}, np.ascontiguousarray(rgba).tobytes(),
                                        {"bytes_per_row": w * 4}, (w, h, 1))
        return tex

    def image(self, path: Path):
        im = np.asarray(Image.open(path).convert("RGBA"))
        return self.texture(im), im.shape[1], im.shape[0]

    def render(self, name: str, frame: Path, overrides: dict | None = None, time: float = 3.2, bpm: float = 120.0,
               flip: bool = False, audio: tuple = (0.0,) * 6) -> np.ndarray:
        """Returns the linear float output, h×w×4, unclamped. `audio`: low/mid/high level, then onset."""
        desc = json.loads((LIB / name / "descriptor.json").read_text())
        tex, iw, ih = self.image(frame)
        pipe = self.pipeline(name)
        self.use_bake(pipe)
        if pipe.keeps_state:
            return self.render_memory(pipe, desc, overrides, time, bpm, audio, tex, iw, ih, flip, name)
        self.write_uniforms(desc, overrides, time, bpm, audio, iw, ih, flip, name=name)
        return self.draw(pipe, self.bind_entries(tex))


def encode(lin: np.ndarray) -> np.ndarray:
    """The final pass: clamp, sRGB encode."""
    c = np.clip(np.nan_to_num(lin[..., :3]), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def to_image(lin: np.ndarray) -> Image.Image:
    return Image.fromarray((encode(lin) * 255 + 0.5).astype(np.uint8))


def contain(path: Path, canvas=CANVAS) -> Image.Image:
    """The untouched source on the canvas, for comparing."""
    im = Image.open(path).convert("RGB")
    s = min(canvas[0] / im.width, canvas[1] / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    out = Image.new("RGB", canvas)
    out.paste(im, ((canvas[0] - im.width) // 2, (canvas[1] - im.height) // 2))
    return out


def entropy(enc01: np.ndarray) -> float:
    luma = enc01[..., 0] * 0.2126 + enc01[..., 1] * 0.7152 + enc01[..., 2] * 0.0722
    hist, _ = np.histogram(luma, bins=256, range=(0, 1))
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def sheet(r: Renderer, names, frames, overrides, out: Path, cols=None):
    out.mkdir(parents=True, exist_ok=True)
    tw = 640
    th = round(tw * r.h / r.w)
    for name in names:
        cols_n = cols or len(frames)
        rows_n = 2
        s = Image.new("RGB", (tw * cols_n, th * rows_n))
        for i, f in enumerate(frames):
            s.paste(contain(f).resize((tw, th), Image.LANCZOS), (i * tw, 0))
            s.paste(to_image(r.render(name, f, overrides)).resize((tw, th), Image.LANCZOS), (i * tw, th))
        ImageDraw.Draw(s).text((6, th + 6), name, fill=(255, 255, 0))
        s.save(out / f"{name}.jpg", quality=88)
        print(out / f"{name}.jpg", flush=True)


def check(r: Renderer, names, pairs, overrides=None):
    black = Path(tempfile.mkdtemp()) / "black.png"
    Image.new("RGB", (64, 64)).save(black)
    print(f"{'effect':14} {'lit %':>6} {'floor':>7} {'boil':>6} {'noise':>6} {'H':>12}  bad")
    for name in names:
        lit, boil, noise, h_out, h_in, bad = [], [], [], [], [], 0
        floor = float(encode(r.render(name, black, overrides)).max())
        for a, b in pairs:
            la, lb = r.render(name, a, overrides), r.render(name, b, overrides)
            bad += int(np.isnan(la).sum() + np.isinf(la).sum())
            bad += int((la[..., :3] < -1e-4).sum())
            ea, eb = encode(la), encode(lb)
            sa = np.asarray(contain(a), dtype=np.float32) / 255
            sb = np.asarray(contain(b), dtype=np.float32) / 255
            lit.append(float((ea.max(axis=-1) > 0.02).mean()) * 100)
            boil.append(float(np.abs(ea - eb).mean() / max(np.abs(sa - sb).mean(), 1e-5)))
            # the same frame with sensor-like noise: no motion, so all change is sensitivity
            arr = np.asarray(Image.open(a).convert("RGB"), dtype=np.float32)
            noisy_path = black.with_name("noisy.png")
            rng = np.random.default_rng(1)
            Image.fromarray(np.clip(arr + rng.normal(0, 3, arr.shape), 0, 255).astype(np.uint8)).save(noisy_path)
            en = encode(r.render(name, noisy_path, overrides))
            noise.append(float(np.abs(ea - en).mean() / max(np.abs(sa - np.asarray(contain(noisy_path), dtype=np.float32) / 255).mean(), 1e-5)))
            h_out.append(entropy(ea))
            h_in.append(entropy(sa))
        print(f"{name:14} {np.mean(lit):6.1f} {floor:7.3f} {np.mean(boil):6.2f} {np.mean(noise):6.2f} "
              f"{np.mean(h_out):5.2f} ({np.mean(h_in):4.2f})  {bad or ''}", flush=True)


def parse_sets(items: list[str]) -> dict:
    """`--set dial=value` overrides: a `#rrggbb` colour stays a string, anything else is a float."""
    ov = {}
    for kv in items:
        k, v = kv.split("=", 1)
        ov[k] = v if v.startswith("#") else float(v)
    return ov


def add_surface_args(ap: argparse.ArgumentParser):
    ap.add_argument("--show", type=Path, help="projects/<show>: bake its pack + conditioning maps for the surface reads")
    ap.add_argument("--pack", type=Path, help="a pack dir to bake instead of the show's (maps need --show)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sheet", "preview", "check"])
    ap.add_argument("effects", nargs="*", help="default: every library effect")
    ap.add_argument("--frames", nargs="+", type=Path, default=[])
    ap.add_argument("--pairs", nargs="+", default=[], help="a,b consecutive frames, for `check`")
    ap.add_argument("--set", action="append", default=[], metavar="dial=value")
    ap.add_argument("--out", type=Path, default=REPO / "test_results" / "fx_still")
    ap.add_argument("--warmup", type=float, default=2.0, metavar="SECONDS",
                    help="memory effects (fn update): seconds simulated at 1/60 s before each still (default 2)")
    ap.add_argument("--strength", type=float, default=1.0, metavar="0..1",
                    help="the operator's strength slider (the engine mixes the input back in by 1 − strength; default 1)")
    add_surface_args(ap)
    a = ap.parse_args()
    names = a.effects or sorted(p.name for p in LIB.iterdir() if (p / "shader.wgsl").exists())
    global DRY
    DRY = 1.0 - min(max(a.strength, 0.0), 1.0)
    ov = parse_sets(a.set)
    r = Renderer()
    r.surface_from_args(a.show, a.pack)
    r.warmup = a.warmup
    if a.cmd == "sheet":
        sheet(r, names, a.frames, ov, a.out)
    elif a.cmd == "preview":
        for name in names:
            # the library's preview shape: 640×480, cover-cropped
            im = to_image(r.render(name, a.frames[0], ov))
            w = im.height * 4 // 3
            im = im.crop(((im.width - w) // 2, 0, (im.width + w) // 2, im.height)).resize((640, 480), Image.LANCZOS)
            im.save(LIB / name / "preview.jpg", quality=85)
            print(LIB / name / "preview.jpg", flush=True)
    else:
        pairs = [tuple(Path(x) for x in p.split(",")) for p in a.pairs]
        if not pairs:
            sys.exit("check needs --pairs a0.png,a1.png")
        check(r, names, pairs, ov)


if __name__ == "__main__":
    main()
