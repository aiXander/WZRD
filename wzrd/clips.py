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


def encode_clip(src: PathLike, dst: Optional[PathLike] = None, codec: Optional[str] = None) -> Dict:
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

    Returns:
        ``{"path", "codec", "size": [w, h], "padded": bool, "fps", "frames", "mb"}``.
    """
    src = Path(src)
    codec = codec or clip_codec_for(src)
    encoder = encoder_args(codec)
    dst = Path(dst) if dst else src.with_suffix(".mov")
    _, _, fps, frames = get_video_info(src)
    vf = [] if codec == "dxv" else ["-vf", "pad=ceil(iw/4)*4:ceil(ih/4)*4:(ow-iw)/2:(oh-ih)/2:black"]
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
              *vf, *encoder, "-c:a", "pcm_s16le", str(tmp)])
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    out = probe_video(dst)
    pw, ph = int(out.get("width") or 0), int(out.get("height") or 0)
    return {
        "path": str(dst), "codec": codec, "size": [pw, ph], "padded": codec != "dxv" and _padded(src, pw, ph),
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


def _cli() -> None:
    p = argparse.ArgumentParser(prog="python -m wzrd.clips", description="Video → playable .mov + thumbnail.")
    p.add_argument("video")
    p.add_argument("--codec", choices=CLIP_CODECS, help="default: DXV, unless the source needs alpha or HAP Q")
    args = p.parse_args()
    info = encode_clip(args.video, codec=args.codec)
    info["thumb"] = thumbnail(args.video, Path(info["path"]).with_suffix(".thumb.jpg"))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    _cli()
