#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["wgpu>=0.20", "numpy", "pillow"]
# ///
"""Render a library clip effect over a real video, offscreen: fx_still.py's renderer, frame by frame.

    uv run scripts/fx_video.py fireflies --clip test_results/subtract/output.mp4 --ss 2 --dur 4 [--set k=v] [--tag t]

Writes into --out (default test_results/fx_video/):
  <effect>[_tag].mp4        source | effect side by side (--nosrc: effect only), at --fps
  <effect>[_tag]_sheet.jpg  6 frames, source over result: what to look at while iterating
  <effect>[_tag]_full.jpg   the middle frame's output at canvas size, for close looks
and prints lit %, floor (brightest output on a black clip: must be 0) and boil (frame-to-frame change
against the source's: under 1 calms a flickery clip; includes real motion).

Stills miss what matters most on generated footage: boil, flicker, anything animated. `--root DIR`
reads effects from DIR before library/effects (a work-in-progress folder). `--feedback` emulates
roadmap §5.16: the effect's own previous output, readable as `sample_feedback(uv)` (the engine has no
such thing yet; prototypes that need it live in library/prototypes/, which the app never loads).
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time as _time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import fx_still  # noqa: E402
import wgpu  # noqa: E402


FEEDBACK_PRELUDE = """
@group(0) @binding(8) var feedback_tex: texture_2d<f32>;
// The layer's own previous output (premultiplied, linear), canvas uv.
fn sample_feedback(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(feedback_tex, image_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
}
"""


def find(name: str, root: Path | None) -> Path:
    for r in ([root] if root else []) + [fx_still.LIB, REPO / "library" / "prototypes"]:
        if (r / name / "shader.wgsl").exists():
            return r / name
    sys.exit(f"no effect {name}")


class VidRenderer(fx_still.Renderer):
    def __init__(self, feedback=False, canvas=fx_still.CANVAS):
        super().__init__(canvas)
        self.feedback = feedback
        self.tex = None
        if feedback:
            d = self.device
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
                {"binding": 8, "visibility": vis, "texture": {"sample_type": "float"}},
            ])
            self.fb = [d.create_texture(size=(self.w, self.h, 1), format="rgba16float",
                                        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
                                        | wgpu.TextureUsage.TEXTURE_BINDING) for _ in range(2)]
            self.fb_i = 0

    def load(self, dirpath: Path):
        d = self.device
        src = self.prelude + (FEEDBACK_PRELUDE if self.feedback else "") + (dirpath / "shader.wgsl").read_text() + self.main
        mod = d.create_shader_module(code=src)
        self.pipe = d.create_render_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[self.bgl]),
            vertex={"module": mod, "entry_point": "vs_main"},
            fragment={"module": mod, "entry_point": "fs_main", "targets": [{"format": "rgba16float"}]},
            primitive={"topology": "triangle-list"},
        )
        self.desc = json.loads((dirpath / "descriptor.json").read_text())

    def upload(self, rgba: np.ndarray):
        h, w = rgba.shape[:2]
        if self.tex is None or self.tex_size != (w, h):
            self.tex = self.device.create_texture(size=(w, h, 1), format="rgba8unorm-srgb",
                                                  usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
            self.tex_size = (w, h)
        self.device.queue.write_texture({"texture": self.tex}, rgba.tobytes(), {"bytes_per_row": w * 4}, (w, h, 1))

    def frame(self, overrides, t, bpm=120.0, audio=(0.0,) * 6):
        d = self.device
        floats, colors = [], []
        for inp in self.desc["inputs"]:
            val = (overrides or {}).get(inp["name"], inp.get("default"))
            if inp["type"] == "float":
                floats.append(float(val))
            elif inp["type"] == "color":
                colors.append(fx_still.hex_color(val))
        assert len(floats) <= 32 and len(colors) <= 4, (len(floats), len(colors))
        floats += [0.0] * (32 - len(floats))
        colors += [(0.0, 0.0, 0.0, 1.0)] * (4 - len(colors))
        iw, ih = self.tex_size
        s = min(self.w / iw, self.h / ih)
        bw, bh = iw * s / self.w, ih * s / self.h
        box = (0.5 - bw / 2, 0.5 - bh / 2, 0.5 + bw / 2, 0.5 + bh / 2)
        beat = (t * bpm / 60) % 1
        bar = (t * bpm / 240) % 1
        d.queue.write_buffer(self.state, 0, struct.pack(
            "<12f4f", t, bar, beat, bpm, *audio, self.depth_bound, 0.0, self.w, self.h, 0.0, 0.0))
        d.queue.write_buffer(self.layer, 0, struct.pack(
            "<4I2f2f4f32f16f4f4f4f4f4f", 0, 0, 0, 1, 0.37, 1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0,
            *floats, *[v for c in colors for v in c], *box,
            1.0, 0.0, 1.0 / (box[2] - box[0]), 1.0 / (box[3] - box[1]),
            0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0,
            0.0, 0.0, 0.0, 0.0))
        entries = [
            {"binding": 0, "resource": self.mask.create_view(dimension="2d-array")},
            {"binding": 1, "resource": self.sampler},
            {"binding": 2, "resource": {"buffer": self.state}},
            {"binding": 3, "resource": {"buffer": self.layer}},
            {"binding": 4, "resource": self.tex.create_view()},
            {"binding": 5, "resource": self.sampler},
            {"binding": 6, "resource": self.tex.create_view()},
            {"binding": 7, "resource": self.depth_tex.create_view()},
        ]
        target = self.target
        if self.feedback:
            prev, target = self.fb[self.fb_i], self.fb[1 - self.fb_i]
            entries.append({"binding": 8, "resource": prev.create_view()})
            self.fb_i = 1 - self.fb_i
        bg = d.create_bind_group(layout=self.bgl, entries=entries)
        enc = d.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": target.create_view(), "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}])
        rp.set_pipeline(self.pipe)
        rp.set_bind_group(0, bg)
        rp.draw(3)
        rp.end()
        d.queue.submit([enc.finish()])
        data = d.queue.read_texture({"texture": target}, {"bytes_per_row": self.w * 8, "rows_per_image": self.h},
                                    (self.w, self.h, 1))
        return np.frombuffer(data, dtype=np.float16).reshape(self.h, self.w, 4).astype(np.float32)


def read_frames(clip: Path, ss: float, dur: float, fps: float, w=1376, h=768):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(ss), "-i", str(clip), "-t", str(dur), "-vf",
           f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,format=rgba", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(clip)], capture_output=True, text=True).stdout.strip().split(",")
    sw, sh = int(probe[0]), int(probe[1])
    s = min(w / sw, h / sh)
    fw, fh = int(sw * s) // 2 * 2, int(sh * s) // 2 * 2
    # ffmpeg rounds; derive from the byte count
    n = len(raw) // (fw * fh * 4)
    if n * fw * fh * 4 != len(raw):
        for fh2 in range(fh - 2, fh + 3):
            for fw2 in range(fw - 2, fw + 3):
                if fw2 * fh2 * 4 and len(raw) % (fw2 * fh2 * 4) == 0:
                    fw, fh = fw2, fh2
        n = len(raw) // (fw * fh * 4)
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, fh, fw, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("effect")
    ap.add_argument("--clip", type=Path, default=REPO / "test_results/subtract/output.mp4")
    ap.add_argument("--ss", type=float, default=2.0)
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--tag", default="")
    ap.add_argument("--feedback", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "test_results" / "fx_video")
    ap.add_argument("--nosrc", action="store_true", help="mp4 shows the effect only")
    ap.add_argument("--audio", default="0,0,0,0,0,0")
    ap.add_argument("--depth", type=Path, help="a depth map for sample_depth (a pack's depth.png)")
    a = ap.parse_args()
    ov = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        ov[k] = v if v.startswith("#") else float(v)
    audio = tuple(float(x) for x in a.audio.split(","))
    a.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(a.clip, a.ss, a.dur, a.fps)
    r = VidRenderer(feedback=a.feedback)
    if a.depth:
        r.set_depth(a.depth)
    r.load(find(a.effect, a.root))
    stem = a.effect + (f"_{a.tag}" if a.tag else "")
    W, H = r.w, r.h
    ow = W if a.nosrc else W * 2
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{H}",
                            "-r", str(a.fps), "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "12M", "-pix_fmt", "yuv420p",
                            str(a.out / f"{stem}.mp4")], stdin=subprocess.PIPE)
    outs, srcs, lits, ms = [], [], [], []
    picks = set(np.linspace(0, len(frames) - 1, 6).round().astype(int).tolist())
    sheet = []
    prev_e = prev_s = None
    boil_e, boil_s = [], []
    for i, fr in enumerate(frames):
        r.upload(fr)
        t0 = _time.perf_counter()
        lin = r.frame(ov, a.ss + i / a.fps, audio=audio)
        ms.append((_time.perf_counter() - t0) * 1000)
        e = (fx_still.encode(lin) * 255 + 0.5).astype(np.uint8)
        src = np.zeros((H, W, 3), np.uint8)
        fh, fw = fr.shape[:2]
        y0, x0 = (H - fh) // 2, (W - fw) // 2
        src[y0:y0 + fh, x0:x0 + fw] = fr[..., :3]
        lits.append(float((e.max(axis=-1) > 5).mean() * 100))
        ef, sf = e.astype(np.float32), src.astype(np.float32)
        if prev_e is not None:
            boil_e.append(np.abs(ef - prev_e).mean())
            boil_s.append(np.abs(sf - prev_s).mean())
        prev_e, prev_s = ef, sf
        enc.stdin.write((e if a.nosrc else np.concatenate([src, e], axis=1)).tobytes())
        if i in picks:
            sheet.append((Image.fromarray(src), Image.fromarray(e)))
        if i == len(frames) // 2:
            Image.fromarray(e).save(a.out / f"{stem}_full.jpg", quality=92)
    enc.stdin.close()
    enc.wait()
    tw, th = 560, round(560 * H / W)
    sh = Image.new("RGB", (tw * 3, th * 4))
    for k, (s_im, e_im) in enumerate(sheet[:6]):
        col, row = k % 3, (k // 3) * 2
        sh.paste(s_im.resize((tw, th)), (col * tw, row * th))
        sh.paste(e_im.resize((tw, th)), (col * tw, (row + 1) * th))
    ImageDraw.Draw(sh).text((6, th + 6), stem, fill=(255, 255, 0))
    sh.save(a.out / f"{stem}_sheet.jpg", quality=87)
    # floor: an all-black frame
    r.upload(np.zeros((64, 64, 4), np.uint8) + np.array([0, 0, 0, 255], np.uint8))
    floor = float(fx_still.encode(r.frame(ov, 3.0)).max())
    boil = np.mean(boil_e) / max(np.mean(boil_s), 1e-5) if boil_e else 0
    print(f"{stem}: lit {np.mean(lits):.1f}%  floor {floor:.3f}  boil {boil:.2f}  "
          f"(harness ms/frame {np.median(ms):.1f})  -> {a.out / (stem + '_sheet.jpg')}")


if __name__ == "__main__":
    main()
