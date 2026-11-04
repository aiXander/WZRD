#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["wgpu>=0.20", "numpy", "pillow"]
# ///
"""Render library clip effects on still frames, offscreen: no engine, no window, no screen.

Composes `effect_prelude + shader.wgsl + effect_main` exactly as the engine does
and draws one full-canvas region into a linear float target, so what comes out
is what the projector gets (minus the warp and masters). wgpu-py's naga isn't
the engine's: a pass here doesn't prove the engine compiles it, the
`region_scissor_is_bit_identical_for_every_shipped_effect` test does.

    uv run scripts/fx_still.py sheet gradientMap inkLines --frames a.png b.png --out /tmp/x
    uv run scripts/fx_still.py sheet inkLines --frames a.png --set radius=3 --set mode=1
    uv run scripts/fx_still.py preview gradientMap --frames a.png     # writes its preview.jpg
    uv run scripts/fx_still.py check --pairs a0.png,a1.png b0.png,b1.png     # every effect, numbers only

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
CANVAS = (1376, 768)


def hex_color(s: str) -> tuple[float, float, float, float]:
    """Raw byte/255 with no sRGB decode, the same as the engine's `parse_color_value`."""
    s = s.lstrip("#")
    return (int(s[0:2], 16) / 255, int(s[2:4], 16) / 255, int(s[4:6], 16) / 255, 1.0)


class Renderer:
    def __init__(self, canvas=CANVAS):
        self.w, self.h = canvas
        self.device = wgpu.gpu.request_adapter_sync(power_preference="high-performance").request_device_sync()
        d = self.device
        self.prelude = (SHADERS / "effect_prelude.wgsl").read_text()
        self.main = (SHADERS / "effect_main.wgsl").read_text()
        self.target = d.create_texture(
            size=(self.w, self.h, 1), format="rgba16float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        self.mask = d.create_texture(
            size=(1, 1, 1), format="r8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        d.queue.write_texture({"texture": self.mask}, b"\xff", {"bytes_per_row": 1}, (1, 1, 1))
        self.sampler = d.create_sampler(mag_filter="linear", min_filter="linear",
                                        address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")
        self.state = d.create_buffer(size=64, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.layer = d.create_buffer(size=320, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        vis = wgpu.ShaderStage.FRAGMENT
        self.bgl = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "texture": {"sample_type": "float", "view_dimension": "2d-array"}},
            {"binding": 1, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 2, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 3, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 4, "visibility": vis, "texture": {"sample_type": "float"}},
            {"binding": 5, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 6, "visibility": vis, "texture": {"sample_type": "float"}},
            {"binding": 7, "visibility": vis, "texture": {"sample_type": "float"}},
        ])
        self.pipelines: dict[str, object] = {}
        self.set_depth(None)

    def set_depth(self, path: Path | None):
        """The map `sample_depth` reads (a pack's `depth.png`, 16-bit grey), or none: `depth_bound()`
        false. Half floats, as the engine holds it (`GpuContext::load_surface_depth`)."""
        if path:
            arr = np.asarray(Image.open(path))
            if arr.ndim == 3:
                arr = arr[..., 0]
            unit = arr / (65535.0 if arr.dtype != np.uint8 else 255.0)
        else:
            unit = np.zeros((1, 1))
        h, w = unit.shape
        self.depth_tex = self.device.create_texture(
            size=(w, h, 1), format="r16float", usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.device.queue.write_texture({"texture": self.depth_tex}, np.ascontiguousarray(unit.astype(np.float16)).tobytes(),
                                        {"bytes_per_row": w * 2}, (w, h, 1))
        self.depth_bound = 1.0 if path else 0.0

    def pipeline(self, name: str):
        if name in self.pipelines:
            return self.pipelines[name]
        d = self.device
        src = self.prelude + (LIB / name / "shader.wgsl").read_text() + self.main
        mod = d.create_shader_module(code=src)
        p = d.create_render_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[self.bgl]),
            vertex={"module": mod, "entry_point": "vs_main"},
            fragment={"module": mod, "entry_point": "fs_main", "targets": [{"format": "rgba16float"}]},
            primitive={"topology": "triangle-list"},
        )
        self.pipelines[name] = p
        return p

    def image(self, path: Path):
        im = Image.open(path).convert("RGBA")
        tex = self.device.create_texture(
            size=(im.width, im.height, 1), format="rgba8unorm-srgb",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.device.queue.write_texture({"texture": tex}, im.tobytes(), {"bytes_per_row": im.width * 4},
                                        (im.width, im.height, 1))
        return tex, im.width, im.height

    def render(self, name: str, frame: Path, overrides: dict | None = None, time: float = 3.2, bpm: float = 120.0,
               flip: bool = False, audio: tuple = (0.0,) * 6, alt: Path | None = None, alt_level: float = 1.0) -> np.ndarray:
        """Returns the linear float output, h×w×4, unclamped. `audio`: low/mid/high level, then onset.
        `alt`: the file `sample_image_alt` reads (the pack's darkened surface), raised by `alt_level`."""
        d = self.device
        desc = json.loads((LIB / name / "descriptor.json").read_text())
        floats, colors = [], []
        for inp in desc["inputs"]:
            val = (overrides or {}).get(inp["name"], inp.get("default"))
            if inp["type"] == "float":
                floats.append(float(val))
            elif inp["type"] == "color":
                colors.append(hex_color(val))
        if len(floats) > 32 or len(colors) > 4:
            raise SystemExit(f"{name}: {len(floats)} floats / {len(colors)} colours; the engine has 32 / 4 slots")
        floats += [0.0] * (32 - len(floats))
        colors += [(0.0, 0.0, 0.0, 1.0)] * (4 - len(colors))
        tex, iw, ih = self.image(frame)
        # contain-fit, the engine's default placement
        s = min(self.w / iw, self.h / ih)
        bw, bh = iw * s / self.w, ih * s / self.h
        box = (0.5 - bw / 2, 0.5 - bh / 2, 0.5 + bw / 2, 0.5 + bh / 2)
        if flip:  # a flipped clip's box has its min edge past its max edge
            box = (box[2], box[1], box[0], box[3])
        bars_time = time
        beat = (bars_time * bpm / 60) % 1
        bar = (bars_time * bpm / 240) % 1
        d.queue.write_buffer(self.state, 0, struct.pack(
            "<12f4f", bars_time, bar, beat, bpm, *audio, self.depth_bound, 0.0, self.w, self.h, 0.0, 0.0))
        d.queue.write_buffer(self.layer, 0, struct.pack(
            "<4I2f2f4f32f16f4f4f4f4f4f", 0, 0, 0, 1, 0.5, 1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0,
            *floats, *[v for c in colors for v in c], *box,
            1.0, 0.0, 1.0 / (box[2] - box[0]), 1.0 / (box[3] - box[1]),
            0.0, 0.0, 1.0, 1.0, float(alt is not None), alt_level, 1.0, 1.0,
            0.0, 0.0, 0.0, 0.0))
        alt_tex = self.image(alt)[0] if alt is not None else tex
        bg = d.create_bind_group(layout=self.bgl, entries=[
            {"binding": 0, "resource": self.mask.create_view(dimension="2d-array")},
            {"binding": 1, "resource": self.sampler},
            {"binding": 2, "resource": {"buffer": self.state}},
            {"binding": 3, "resource": {"buffer": self.layer}},
            {"binding": 4, "resource": tex.create_view()},
            {"binding": 5, "resource": self.sampler},
            {"binding": 6, "resource": alt_tex.create_view()},
            {"binding": 7, "resource": self.depth_tex.create_view()},
        ])
        enc = d.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": self.target.create_view(), "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])
        rp.set_pipeline(self.pipeline(name))
        rp.set_bind_group(0, bg)
        rp.draw(3)
        rp.end()
        d.queue.submit([enc.finish()])
        data = d.queue.read_texture({"texture": self.target}, {"bytes_per_row": self.w * 8, "rows_per_image": self.h},
                                    (self.w, self.h, 1))
        arr = np.frombuffer(data, dtype=np.float16).reshape(self.h, self.w, 4).astype(np.float32)
        return arr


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sheet", "preview", "check"])
    ap.add_argument("effects", nargs="*", help="default: every library effect")
    ap.add_argument("--frames", nargs="+", type=Path, default=[])
    ap.add_argument("--pairs", nargs="+", default=[], help="a,b consecutive frames, for `check`")
    ap.add_argument("--set", action="append", default=[], metavar="dial=value")
    ap.add_argument("--out", type=Path, default=REPO / "test_results" / "fx_still")
    a = ap.parse_args()
    names = a.effects or sorted(p.name for p in LIB.iterdir() if (p / "shader.wgsl").exists())
    ov: dict = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        ov[k] = v if v.startswith("#") else float(v)
    r = Renderer()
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
