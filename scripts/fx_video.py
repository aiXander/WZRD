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
reads effects from DIR before library/effects (a work-in-progress folder).
`--show projects/<show>` (or `--pack <dir>`) gives the surface reads that show's wall, as in fx_still.py;
`--depth <png>` binds only a depth map. An effect with `fn prepare` (shader-memory P1) is baked
once on that surface before the first frame, as in fx_still.py.

Memory (shader-memory K1, K2, K11) is automatic: an effect whose body defines `fn update(uv)` runs
the engine's order every frame, `update` into a canvas-sized ping-pong memory (reading last frame's
with `sample_feedback`) at `state.dt` = 1/fps (clamped to 1/15 s, as the engine does), then
`effect()` reading the memory just written (a descriptor's `"memory": {"steps", "scale"}` runs
as the engine does, see fx_still.py). The memory starts at 0 on the first frame of the clip,
so the film shows the effect growing from empty, as after a TAKE. `--feedback` is kept for old
command lines and does nothing (it warns when the effect has no `update`); the old emulation (the
effect's own previous output at binding 8) is gone. The floor check clears the memory first.
Slots (`fn tick(i)`, K12) run the same way: one tick a frame before the updates, from 0.

    uv run scripts/fx_video.py lightTrails --clip clip.mp4 --fps 30 --dur 8   # a memory effect
"""
from __future__ import annotations

import argparse
import json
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


def find(name: str, root: Path | None) -> Path:
    for r in ([root] if root else []) + [fx_still.LIB, REPO / "library" / "prototypes"]:
        if (r / name / "shader.wgsl").exists():
            return r / name
    sys.exit(f"no effect {name}")


class VidRenderer(fx_still.Renderer):
    def __init__(self, canvas=fx_still.CANVAS):
        super().__init__(canvas)
        self.tex = None
        self.dt = fx_still.MEMORY_DT  # a memory effect's state.dt: 1 / the film's fps

    def load(self, dirpath: Path):
        self.pipe = self.make_pipeline((dirpath / "shader.wgsl").read_text())
        self.desc = json.loads((dirpath / "descriptor.json").read_text())
        self.memory_clear(self.desc)
        self.use_bake(self.pipe)  # an effect with `fn prepare`: baked once on this surface (P1)

    @property
    def has_memory(self) -> bool:
        """A memory (`fn update`) or slots (`fn tick`, K12): frame by frame from 0."""
        return self.pipe.keeps_state

    def upload(self, rgba: np.ndarray):
        h, w = rgba.shape[:2]
        if self.tex is None or self.tex_size != (w, h):
            self.tex = self.device.create_texture(size=(w, h, 1), format="rgba8unorm-srgb",
                                                  usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
            self.tex_size = (w, h)
        self.device.queue.write_texture({"texture": self.tex}, rgba.tobytes(), {"bytes_per_row": w * 4}, (w, h, 1))

    def frame(self, overrides, t, bpm=120.0, audio=(0.0,) * 6):
        """One engine frame: for a memory effect its update, then the effect."""
        if self.has_memory:
            return self.memory_frame(self.pipe, self.desc, overrides, t, bpm, audio, self.tex, *self.tex_size,
                                     seed=0.37, dt=self.dt)
        self.write_uniforms(self.desc, overrides, t, bpm, audio, *self.tex_size, seed=0.37)
        return self.draw(self.pipe, self.bind_entries(self.tex))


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
    ap.add_argument("--feedback", action="store_true",
                    help="no-op, kept for old command lines: an effect with fn update runs its memory anyway")
    ap.add_argument("--out", type=Path, default=REPO / "test_results" / "fx_video")
    ap.add_argument("--nosrc", action="store_true", help="mp4 shows the effect only")
    ap.add_argument("--audio", default="0,0,0,0,0,0")
    ap.add_argument("--depth", type=Path, help="only a depth map for sample_depth (a pack's depth.png)")
    fx_still.add_surface_args(ap)
    a = ap.parse_args()
    ov = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        ov[k] = v if v.startswith("#") else float(v)
    audio = tuple(float(x) for x in a.audio.split(","))
    a.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(a.clip, a.ss, a.dur, a.fps)
    r = VidRenderer()
    r.dt = 1.0 / a.fps
    if a.depth:
        r.set_depth(a.depth)
    r.surface_from_args(a.show, a.pack)
    r.layer_wall = a.wall
    r.load(find(a.effect, a.root))
    if a.feedback and not r.has_memory:
        print(f"{a.effect}: --feedback does nothing: it defines no fn update(uv), so it has no memory",
              file=sys.stderr)
    stem = a.effect + (f"_{a.tag}" if a.tag else "")
    W, H = r.w, r.h
    ow = W if a.nosrc else W * 2
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{H}",
                            "-r", str(a.fps), "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "12M", "-pix_fmt", "yuv420p",
                            str(a.out / f"{stem}.mp4")], stdin=subprocess.PIPE)
    lits, ms = [], []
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
    r.memory_clear(r.desc)  # the trail of the film isn't the floor
    floor = float(fx_still.encode(r.frame(ov, 3.0)).max())
    boil = np.mean(boil_e) / max(np.mean(boil_s), 1e-5) if boil_e else 0
    steps = " + ".join(([f"{r.mem_steps} update(s)"] if r.pipe.update is not None else [])
                       + (["1 tick"] if r.pipe.tick is not None else []))
    mem = (f"  memory: {len(frames)} frames × {steps} at dt {min(r.dt, fx_still.MEMORY_DT_MAX):.4f}"
           if r.has_memory else "")
    print(f"{stem}: lit {np.mean(lits):.1f}%  floor {floor:.3f}  boil {boil:.2f}{mem}  "
          f"(harness ms/frame {np.median(ms):.1f})  -> {a.out / (stem + '_sheet.jpg')}")


if __name__ == "__main__":
    main()
