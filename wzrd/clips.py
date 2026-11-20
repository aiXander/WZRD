"""
Playable clips for the realtime engine: DXV / HAP transcode, thumbnails, stills.

The engine plays DXV3 DXT1 and HAP (all-intra → seamless loops, free seeks,
GPU-native BC textures), so every rendered mp4 that should reach the wall
goes through :func:`encode_clip` (DXV by default). The clip-file layout around it (gig contract C3: ``<stem>.mp4`` →
``<stem>.mov`` + ``<stem>.thumb.jpg``) is the MCP's job; this module only runs
ffmpeg.

Usage::

    python -m wzrd.clips clip.mp4                # → clip.mov + clip.thumb.jpg
    python -m wzrd.clips clip.mp4 --codec hap_q
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Union

from .utils import get_video_info

PathLike = Union[str, Path]

#: What a conversion can write: all decode in the engine (render-core `video.rs`).
#: `dxv` is DXV3 DXT1; the rest are the ffmpeg `hap` encoder's formats.
CLIP_CODECS = ("dxv", "hap", "hap_q", "hap_alpha")
THUMB_WIDTH = 320
#: Below this, ffmpeg's decoder shears DXV clips whose width isn't a multiple of 16, with no error.
MIN_FFMPEG_FOR_DXV = (9, 0)
#: A DXV frame's tag, as its first four bytes read on disk (a little-endian fourcc).
_DXV_TAGS = {b"1TXD": "DXT1", b"5TXD": "DXT5", b"6GCY": "YCG6", b"01GY": "YG10"}
_ALPHA_FORMATS = ("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya", "pal8")
_log = logging.getLogger(__name__)
_FFMPEG_FULL = "brew unlink ffmpeg && brew link --overwrite --force ffmpeg-full"


def _encoders() -> Optional[Set[str]]:
    """The encoders ffmpeg lists, or None if there is no ffmpeg to ask."""
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    return {parts[1] for parts in map(str.split, out.splitlines()) if len(parts) >= 2}


def _missing_encoder(name: str) -> str:
    return f"ffmpeg has no `{name}` encoder. Homebrew's plain ffmpeg lacks `hap`; on a Mac run: {_FFMPEG_FULL}"


def require_encoder(name: str) -> None:
    """Fail with what to do, before a conversion dies on ffmpeg's own error tail."""
    encoders = _encoders()
    if encoders is None:
        raise RuntimeError("ffmpeg not found on PATH")
    if name not in encoders:
        raise RuntimeError(_missing_encoder(name))


def ffmpeg_problems() -> List[str]:
    """What's wrong with this machine's ffmpeg for clips; empty when all is well.
    A build whose version doesn't parse (a git snapshot) isn't reported as old."""
    encoders = _encoders()
    if encoders is None:
        return ["ffmpeg not found on PATH"]
    problems = [_missing_encoder(name) for name in ("hap", "dxv") if name not in encoders]
    version = _ffmpeg_version()
    if version and version < MIN_FFMPEG_FOR_DXV:
        problems.append(f"ffmpeg {version[0]}.{version[1]} is below {MIN_FFMPEG_FOR_DXV[0]}.{MIN_FFMPEG_FOR_DXV[1]}: "
                        "thumbnails and conversions of DXV clips whose width isn't a multiple of 16 come out sheared")
    return problems


def _ffmpeg_version() -> Optional[tuple]:
    first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.partition("\n")[0]
    version = re.match(r"ffmpeg version n?(\d+)\.(\d+)", first)
    return tuple(map(int, version.groups())) if version else None


@lru_cache(maxsize=4)
def _writes_dxv(ffmpeg: Optional[str]) -> bool:
    """Per ffmpeg binary, so a batch asks once. A version that doesn't parse (a git snapshot) isn't old."""
    if not ffmpeg:
        return False
    version = _ffmpeg_version()
    ok = "dxv" in (_encoders() or ()) and not (version and version < MIN_FFMPEG_FOR_DXV)
    if not ok:
        _log.warning("this ffmpeg can't write DXV (needs >= %d.%d with the encoder): new clips are HAP",
                     *MIN_FFMPEG_FOR_DXV)
    return ok


def default_clip_codec() -> str:
    """What a conversion writes unless the source calls for more: DXV, or HAP on an older ffmpeg."""
    return "dxv" if _writes_dxv(shutil.which("ffmpeg")) else "hap"


def clip_codec_for(src: PathLike) -> str:
    """The codec a conversion of *src* writes: one that keeps its alpha or its HAP Q colour, else the default."""
    return {"alpha": "hap_alpha", "q": "hap_q"}.get(_colour(src)) or default_clip_codec()


def encoder_args(codec: str) -> list:
    """The ffmpeg args that write *codec*, once its encoder is known to exist."""
    if codec not in CLIP_CODECS:
        raise ValueError(f"codec must be one of {CLIP_CODECS}, got {codec!r}")
    encoder = "dxv" if codec == "dxv" else "hap"
    require_encoder(encoder)
    return ["-c:v", encoder, "-format", "dxt1" if codec == "dxv" else codec]


def _run(cmd: list) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-3:]
        raise RuntimeError(f"ffmpeg failed: {' | '.join(tail)}")


def _duration(path: PathLike) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out or 0.0)


def probe_video(path: PathLike, entries: str = "codec_name,codec_tag_string,width,height,pix_fmt",
                *, count_packets: bool = False) -> Dict:
    """The first video stream's ffprobe *entries* (default codec, tag, size and ``pix_fmt``;
    *count_packets* reads the file through for ``nb_read_packets``); empty if there is none to read."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", *(["-count_packets"] if count_packets else []),
         "-show_entries", f"stream={entries}", "-of", "json", str(path)],
        capture_output=True, text=True,
    ).stdout
    streams = json.loads(out or "{}").get("streams") or []
    return streams[0] if streams else {}


def is_video(path: PathLike) -> bool:
    """Does ffmpeg find a video stream in it? (Not a damaged file, not audio with a video extension.)"""
    return bool(probe_video(path))


def dxv_tag(path: PathLike) -> Optional[str]:
    """A DXV's variant from its first frame: "DXT1", "DXT5", "YCG6", "YG10"; None for an old header."""
    head = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:V:0", "-c", "copy", "-frames:v", "1",
         "-f", "rawvideo", "-"],
        capture_output=True,
    ).stdout[:4]
    return _DXV_TAGS.get(head)


def _colour(path: PathLike) -> str:
    """What a conversion of this video must keep: "alpha", "q" (HAP Q colour) or "plain".
    A DXV decodes as rgba whatever it holds, so it goes by its tag; an old header might hold alpha."""
    info = probe_video(path)
    if info.get("codec_name") == "dxv":
        return {"DXT1": "plain", "YCG6": "q"}.get(dxv_tag(path), "alpha")
    if info.get("codec_tag_string") == "HapY":
        return "q"
    return "alpha" if (info.get("pix_fmt") or "").startswith(_ALPHA_FORMATS) else "plain"


def has_alpha(path: PathLike) -> bool:
    """Does the video carry an alpha channel (ProRes 4444, PNG, QTRLE, VP9 alpha, DXV DXT5…)?"""
    return _colour(path) == "alpha"


#: Aspect ratios within this fraction of the canvas's are cropped to it (centred);
#: further off, the whole picture is kept and only scaled down.
CANVAS_CROP_TOLERANCE = 0.10
#: Above this a clip only costs disk and decode time: the engine renders at the display's rate.
MAX_CLIP_FPS = 60


def _block(x: float) -> int:
    """To a multiple of 4: BC textures work in 4x4 blocks, so HAP needs no pad."""
    return max(4, int(round(x / 4)) * 4)


def canvas_fit(size: tuple, canvas: tuple, mode: str = "auto",
               tolerance: float = CANVAS_CROP_TOLERANCE) -> Dict:
    """How a *size* (w, h) video fits a show's *canvas* (w, h), never upscaled.

    ``mode``: ``"crop"`` centre-crops to the canvas aspect, then scales down to it;
    ``"contain"`` keeps the whole picture, scaled down to fit inside the canvas;
    ``"auto"`` crops when the aspects are within *tolerance* of each other, else contains.

    Returns ``{"mode", "size": [w, h], "vf": ffmpeg filter or None}`` (None: already fits).
    """
    if mode not in ("auto", "crop", "contain"):
        raise ValueError(f"mode must be auto, crop or contain, got {mode!r}")
    w, h = int(size[0]), int(size[1])
    cw, ch = int(canvas[0]), int(canvas[1])
    a, c = w / h, cw / ch
    if mode == "auto":
        mode = "crop" if max(a / c, c / a) - 1 <= tolerance else "contain"
    filters = []
    if mode == "crop":
        kw, kh = min(w, h * c), min(h, w / c)
        if kw > cw:  # cropped, then scaled down to exactly the canvas
            w, h = int(kw) // 2 * 2, int(kh) // 2 * 2
            filters += [f"crop={w}:{h}", f"scale={cw}:{ch}:flags=lanczos"]
            w, h = cw, ch
        elif (int(kw) // 4 * 4, int(kh) // 4 * 4) != (w, h):  # smaller than the canvas: cropped only
            w, h = max(4, int(kw) // 4 * 4), max(4, int(kh) // 4 * 4)
            filters.append(f"crop={w}:{h}")
    else:
        s = min(cw / w, ch / h, 1.0)
        if s < 1:
            w, h = _block(w * s), _block(h * s)
            filters.append(f"scale={w}:{h}:flags=lanczos")
    if filters:
        filters.append("setsar=1")
    return {"mode": mode, "size": [w, h], "vf": ",".join(filters) or None}


def encode_clip(src: PathLike, dst: Optional[PathLike] = None, codec: Optional[str] = None,
                vf: Optional[str] = None, max_fps: Optional[float] = None) -> Dict:
    """Transcode a video to a ``.mov`` the engine can play.

    DXV keeps the source size: the encoder pads its own texture. HAP's encoder
    refuses sizes other than multiples of 4 (BC textures work in 4x4 blocks),
    so odd dimensions are padded (centred, black — additive projection makes
    black free). Frame rate and frame count are kept, and so is the first audio track (as PCM).
    Rotation metadata (a phone video) is applied by ffmpeg before the pad, so
    the pad is written in terms of the frame it receives.

    Args:
        src: Source video (any ffmpeg-readable format).
        dst: Output path; default ``<src stem>.mov`` next to *src*.
        codec: ``"dxv"`` (DXT1, smallest), ``"hap"`` (DXT1), ``"hap_q"``
            (better colour, ~2x size) or ``"hap_alpha"``. Default:
            :func:`clip_codec_for`.
        vf: An ffmpeg filter run on each frame first (e.g. :func:`canvas_fit`'s ``vf``).
        max_fps: Drop frames down to this rate when the source runs faster.

    Returns:
        ``{"path", "codec", "size": [w, h], "padded": bool, "fps", "frames", "mb"}``.
    """
    src = Path(src)
    codec = codec or clip_codec_for(src)
    encoder = encoder_args(codec)
    dst = Path(dst) if dst else src.with_suffix(".mov")
    _, _, fps, frames = get_video_info(src)
    chain = [vf] if vf else []
    if max_fps and fps > max_fps:
        chain.append(f"fps={max_fps:g}")
        fps, frames = max_fps, round(frames * max_fps / fps)
    if codec != "dxv":
        chain.append("pad=ceil(iw/4)*4:ceil(ih/4)*4:(ow-iw)/2:(oh-ih)/2:black")
    vf_args = ["-vf", ",".join(chain)] if chain else []
    # Temp file + rename: a reader (the engine playing the old clip) keeps its
    # inode and never sees a half-written file.
    tmp = dst.with_name(f".{dst.stem}.tmp{dst.suffix}")
    try:
        # V, not v: skips a cover image attached to the file. Niced: a batch
        # import may run while the engine plays a show.
        # The first audio track rides along as PCM (what Resolume writes next to DXV;
        # a future clip-sound player reads it without an AAC decoder). The engine reads
        # only the video track (video.rs), so playback is unchanged.
        _run(["nice", "-n", "10", "ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", "0:V:0", "-map", "0:a:0?",
              *vf_args, *encoder, "-c:a", "pcm_s16le", str(tmp)])
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    out = probe_video(dst)
    pw, ph = int(out.get("width") or 0), int(out.get("height") or 0)
    return {
        "path": str(dst), "codec": codec, "size": [pw, ph], "padded": codec != "dxv" and not vf and _padded(src, pw, ph),
        "fps": round(fps, 3), "frames": frames, "mb": round(dst.stat().st_size / 1e6, 1),
    }


def _padded(src: PathLike, w: int, h: int) -> bool:
    """Did the transcode have to grow the frame? Either way round: a rotated source reports its stored size."""
    info = probe_video(src)
    size = {int(info.get("width") or 0), int(info.get("height") or 0)}
    return size != {w, h}


def thumbnail(src: PathLike, dst: PathLike, width: int = THUMB_WIDTH) -> str:
    """The middle frame of *src* as a JPEG *width* px wide."""
    t = _duration(src) / 2
    _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src),
          "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "3", str(dst)])
    return str(dst)


def extract_frame(src: PathLike, at: Union[float, str], dst: PathLike) -> str:
    """One frame as a still: *at* = seconds, ``"first"`` or ``"last"``.

    ``"last"`` decodes the final second and keeps the last frame written,
    which is exact for any frame rate (a seek to the duration is not).
    """
    if at == "first":
        cmd = ["-i", str(src), "-frames:v", "1"]
    elif at == "last":
        cmd = ["-sseof", "-1", "-i", str(src), "-update", "1"]
    else:
        cmd = ["-ss", f"{float(at):.3f}", "-i", str(src), "-frames:v", "1"]
    _run(["ffmpeg", "-y", "-v", "error", *cmd, str(dst)])
    if not Path(dst).is_file():
        raise RuntimeError(f"no frame at {at!r} in {src}")
    return str(dst)


#: Clip codecs whose `.mp4` master, if one sits beside them, is read instead of the clip.
_BC_CODECS = ("hap", "dxv")


def clip_stream(path: PathLike) -> Dict:
    """The first video stream's codec, size, frame rate and exact frame count (``nb_read_packets``)."""
    return probe_video(path, "codec_name,codec_tag_string,width,height,avg_frame_rate,nb_read_packets",
                       count_packets=True)


def frame_rate(stream: Dict) -> tuple:
    """A :func:`clip_stream`'s frame rate as ``(num, den)``; ``(0, 1)`` when unreadable."""
    num, _, den = str(stream.get("avg_frame_rate") or "0/0").partition("/")
    return int(num), int(den or 1)


def clip_master(clip: Path, stream: Dict) -> Path:
    """What to read *clip*'s frames from: the `.mp4` beside a HAP / DXV when it holds the
    same frames (one generation less of BC compression), else the clip itself. Sizes
    compare rounded up to 4 on both sides: a HAP's is, a DXV reports its true size."""
    mp4 = clip.with_suffix(".mp4")
    if stream.get("codec_name") in _BC_CODECS and mp4.exists():
        m = clip_stream(mp4)
        same_size = all((int(m.get(k) or 0) + 3) // 4 == (int(stream[k]) + 3) // 4 for k in ("width", "height"))
        if same_size and m.get("nb_read_packets") == stream.get("nb_read_packets") and frame_rate(m) == frame_rate(stream):
            return mp4
    return clip


#: How long the end of a clip fades into its start in :func:`seamless_loop`.
SEAMLESS_FADE_S = 1.0


def seamless_loop(src: PathLike, dst: PathLike, fade_s: float = SEAMLESS_FADE_S,
                  stop: Optional[threading.Event] = None) -> Dict:
    """Write *dst*: *src* as a clip whose end flows into its start, so it loops without a jump.

    The last *fade_s* seconds are cross-faded over the first *fade_s* (in linear light,
    so the overlap adds up like two projectors instead of dipping darker), and the
    clip gets that much shorter. The result starts *fade_s* in and ends on the
    blend, so its last frame leads straight into its first. The fade is capped at a
    third of the clip. Same codec as *src* (alpha and HAP Q kept); sides padded to
    multiples of 4 (black, which projects as nothing); the audio track is dropped.

    Args:
        src: A clip or any video; a HAP / DXV is read from its `.mp4` master when one sits beside it.
        dst: Output `.mov`, written to a temp file and renamed.
        fade_s: Length of the cross-fade in seconds.
        stop: Set it to abandon the run; raises `RuntimeError`, nothing lands.

    Returns:
        ``{"path", "codec", "size": [w, h], "fps", "frames", "fade_frames", "mb", "source"}``.
    """
    from collections import deque

    import numpy as np

    from .utils import srgb_decode, srgb_encode

    src, dst = Path(src), Path(dst)
    stream = clip_stream(src)
    if not stream:
        raise ValueError(f"no video stream in {src}")
    num, den = frame_rate(stream)
    if not num or not den:
        raise ValueError(f"can't read the frame rate of {src}")
    n = int(stream.get("nb_read_packets") or 0)
    fade = min(round(fade_s * num / den), n // 3)
    if fade < 2:
        raise ValueError(f"{src.name} is too short to cross-fade into itself ({n} frames)")
    codec = clip_codec_for(src)
    encoder = encoder_args(codec)
    width = (int(stream["width"]) + 3) // 4 * 4
    height = (int(stream["height"]) + 3) // 4 * 4
    source = clip_master(src, stream)
    size = width * height * 4

    def blend(tail: bytes, head: bytes, a: float) -> bytes:
        t = np.frombuffer(tail, np.uint8).reshape(height, width, 4)
        h = np.frombuffer(head, np.uint8).reshape(height, width, 4)
        out = np.empty_like(t)
        out[..., :3] = srgb_encode(srgb_decode(t[..., :3]) * (1 - a) + srgb_decode(h[..., :3]) * a)
        out[..., 3] = np.round(t[..., 3] * (1 - a) + h[..., 3] * a).astype(np.uint8)
        return out.tobytes()

    tmp = dst.with_name(f".{dst.stem}.tmp{dst.suffix}")
    procs: list = []
    written = 0
    try:
        # Niced like make_playable: this may run while the engine plays a show.
        decode = subprocess.Popen(
            ["nice", "-n", "10", "ffmpeg", "-v", "error", "-i", str(source), "-map", "0:V:0", "-an",
             "-vf", "pad=ceil(iw/4)*4:ceil(ih/4)*4:(ow-iw)/2:(oh-ih)/2:black", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(decode)
        encode = subprocess.Popen(
            ["nice", "-n", "10", "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
             "-s", f"{width}x{height}", "-framerate", f"{num}/{den}", "-i", "pipe:0", *encoder, str(tmp)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(encode)
        # One pass, 2 x fade frames in memory: the head is kept for the end, the body
        # streams through a fade-long delay, so what is left at EOF is the tail.
        head: list = []
        tail: deque = deque()
        while (frame := decode.stdout.read(size)) and len(frame) == size:
            if stop is not None and stop.is_set():
                raise RuntimeError("cancelled")
            if len(head) < fade:
                head.append(frame)
                continue
            tail.append(frame)
            if len(tail) > fade:
                encode.stdin.write(tail.popleft())
                written += 1
        if len(tail) < fade:
            raise ValueError(f"{src.name} ended early: {len(head) + len(tail)} frames, expected {n}")
        # Eased, and exactly the original frame at both ends: the steps into and out of
        # the blend are ordinary frame steps, with no trace of the other clip end
        # (in linear light, even 4 % of a bright frame shows on a dark one).
        for i, (t, h) in enumerate(zip(tail, head)):
            x = i / (fade - 1)
            encode.stdin.write(blend(t, h, x * x * (3 - 2 * x)))
            written += 1
        encode.stdin.close()
        for label, p in (("decode", decode), ("encode", encode)):
            if p.wait() != 0:
                tail_err = p.stderr.read().decode(errors="replace").strip().splitlines()[-3:]
                raise RuntimeError(f"{label} failed: {' | '.join(tail_err) or p.returncode}")
        tmp.replace(dst)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()
            if p.stderr:
                p.stderr.close()
        tmp.unlink(missing_ok=True)
    return {
        "path": str(dst), "codec": codec, "size": [width, height], "fps": round(num / den, 3),
        "frames": written, "fade_frames": fade, "mb": round(dst.stat().st_size / 1e6, 1), "source": str(source),
    }


def _cli() -> None:
    p = argparse.ArgumentParser(prog="python -m wzrd.clips", description="Video → playable .mov + thumbnail.")
    p.add_argument("video")
    p.add_argument("--codec", choices=CLIP_CODECS, help="default: DXV, unless the source needs alpha or HAP Q")
    p.add_argument("--seamless", type=float, metavar="SECONDS",
                   help="instead: write <stem>_seamless.mov, the end cross-faded into the start over SECONDS")
    args = p.parse_args()
    if args.seamless:
        src = Path(args.video)
        print(json.dumps(seamless_loop(src, src.with_name(f"{src.stem}_seamless.mov"), args.seamless), indent=2))
        return
    info = encode_clip(args.video, codec=args.codec)
    info["thumb"] = thumbnail(args.video, Path(info["path"]).with_suffix(".thumb.jpg"))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    _cli()
