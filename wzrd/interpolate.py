"""
Bake in-between frames into a clip, so it stays smooth when slowed down live.

The result is a new HAP at the same duration and fps x factor: a clip's speed, trim
and loop length mean the same on it. The backend is Apple's VideoToolbox frame
interpolator, through a small Swift pipe (`native/vt_interpolate.swift`) built on
first use. ffmpeg decodes into it and encodes out of it, so no frame touches disk.

macOS only for now: `available()` says no elsewhere and the app hides the action.
A non-macOS backend (RIFE) is planned behind the same two functions.

Usage:
    python -m wzrd.interpolate clip.mov --factor 4 -o clip_smooth4x.mov
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from .clips import HAP_FORMATS, _probe_video

PathLike = Union[str, Path]

FACTORS = (2, 4, 8)
MIN_MACOS = (15, 4)
_SOURCE = Path(__file__).parent / "native" / "vt_interpolate.swift"
#: HAP flavours whose image is colour only: the interpolator has no alpha to keep.
_HAP_TAGS = {"Hap1": "hap", "HapY": "hap_q"}


def available() -> Tuple[bool, Optional[str]]:
    """Can this machine interpolate? ``(True, None)``, or ``(False, why not)``."""
    if sys.platform != "darwin":
        return False, "frame interpolation is macOS only for now"
    version = tuple(int(p) for p in platform.mac_ver()[0].split(".")[:2])
    if version < MIN_MACOS:
        return False, "frame interpolation needs macOS 15.4 or newer"
    if not _swiftc():
        return False, "frame interpolation needs the Xcode command line tools (xcode-select --install)"
    return True, None


def _swiftc() -> Optional[str]:
    # A GUI-launched hub has no shell PATH; this is where the tools' shim lives.
    return shutil.which("swiftc") or ("/usr/bin/swiftc" if Path("/Library/Developer/CommandLineTools").exists() else None)


def _helper() -> Path:
    """The built Swift pipe, keyed by its source: an edit rebuilds it."""
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:12]
    binary = Path.home() / ".cache" / "wzrd" / f"vt_interpolate-{digest}"
    if binary.exists():
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    tmp = binary.with_name(f".{binary.name}.tmp{threading.get_ident()}")
    proc = subprocess.run([_swiftc() or "swiftc", "-O", str(_SOURCE), "-o", str(tmp)], capture_output=True, text=True)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"couldn't build the interpolator: {proc.stderr.strip()[-400:]}")
    tmp.replace(binary)
    return binary


def _stream(path: PathLike) -> Dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-count_packets", "-show_entries",
         "stream=codec_name,codec_tag_string,width,height,avg_frame_rate,nb_read_packets", "-of", "json", str(path)],
        capture_output=True, text=True,
    ).stdout
    streams = json.loads(out or "{}").get("streams") or []
    return streams[0] if streams else {}


def _rate(stream: Dict) -> Tuple[int, int]:
    num, _, den = str(stream.get("avg_frame_rate") or "0/0").partition("/")
    return int(num), int(den or 1)


def _master(clip: Path, stream: Dict) -> Path:
    """The clip's `.mp4` beside it when it is the same frames: one generation less
    of BC compression going into the interpolator. Else the clip itself."""
    mp4 = clip.with_suffix(".mp4")
    if mp4.exists():
        m = _stream(mp4)
        same_size = all((int(m.get(k) or 0) + 3) // 4 * 4 == int(stream[k]) for k in ("width", "height"))
        if same_size and m.get("nb_read_packets") == stream.get("nb_read_packets") and _rate(m) == _rate(stream):
            return mp4
    return clip


def smooth_clip(
    src: PathLike, dst: PathLike, factor: int = 4, stop: Optional[threading.Event] = None
) -> Dict:
    """Write *dst*: *src* as a HAP with *factor* times the frames, same duration.

    Args:
        src: A HAP clip (colour only: a clip with alpha is refused) or any video.
        dst: Output `.mov`, written to a temp file and renamed.
        factor: Frames out per frame in, one of `FACTORS`.
        stop: Set it to abandon the run; raises `RuntimeError`, nothing lands.

    Returns:
        ``{"path", "codec", "size": [w, h], "fps", "frames", "mb", "source"}``.
    """
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    if factor not in FACTORS:
        raise ValueError(f"factor must be one of {FACTORS}, got {factor}")
    src, dst = Path(src), Path(dst)
    stream = _stream(src)
    if not stream:
        raise ValueError(f"no video stream in {src}")
    if stream.get("codec_name") == "hap":
        codec = _HAP_TAGS.get(stream.get("codec_tag_string"))
        if codec is None:
            raise ValueError("this clip has an alpha channel, which frame interpolation can't keep")
    else:
        codec = "hap"
        if (_probe_video(src).get("pix_fmt") or "").startswith(("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya", "pal8")):
            raise ValueError("this video has an alpha channel, which frame interpolation can't keep")
    assert codec in HAP_FORMATS
    width = (int(stream["width"]) + 3) // 4 * 4
    height = (int(stream["height"]) + 3) // 4 * 4
    num, den = _rate(stream)
    if not num or not den:
        raise ValueError(f"can't read the frame rate of {src}")
    source = _master(src, stream) if stream.get("codec_name") == "hap" else src

    helper = _helper()
    tmp = dst.with_name(f".{dst.stem}.tmp{dst.suffix}")
    procs: list[subprocess.Popen] = []
    try:
        # Niced like to_hap: this may run while the engine plays a show.
        decode = subprocess.Popen(
            ["nice", "-n", "10", "ffmpeg", "-v", "error", "-i", str(source), "-map", "0:V:0", "-an",
             "-vf", "pad=ceil(iw/4)*4:ceil(ih/4)*4:(ow-iw)/2:(oh-ih)/2:black", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(decode)
        interpolate = subprocess.Popen(
            ["nice", "-n", "10", str(helper), str(width), str(height), str(factor)],
            stdin=decode.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(interpolate)
        decode.stdout.close()  # the helper owns the read end now: it sees EOF, ffmpeg sees a dead reader
        encode = subprocess.Popen(
            ["nice", "-n", "10", "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
             "-s", f"{width}x{height}", "-framerate", f"{num * factor}/{den}", "-i", "pipe:0",
             "-c:v", "hap", "-format", codec, str(tmp)],
            stdin=interpolate.stdout, stderr=subprocess.PIPE,
        )
        procs.append(encode)
        interpolate.stdout.close()

        # Stderr is small (errors only), and a pipe that isn't drained can't fill before exit.
        while encode.poll() is None:
            if stop is not None and stop.wait(0.2):
                for p in procs:
                    p.kill()
                raise RuntimeError("cancelled")
            if stop is None:
                try:
                    encode.wait(0.2)
                except subprocess.TimeoutExpired:
                    pass
        for p in procs:
            p.wait()
        for label, p in (("decode", decode), ("interpolate", interpolate), ("encode", encode)):
            if p.returncode != 0:
                tail = p.stderr.read().decode(errors="replace").strip().splitlines()[-3:]
                raise RuntimeError(f"{label} failed: {' | '.join(tail) or p.returncode}")
        tmp.replace(dst)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            if p.stderr:
                p.stderr.close()
        tmp.unlink(missing_ok=True)

    out = _stream(dst)
    return {
        "path": str(dst), "codec": codec, "size": [width, height], "fps": round(num * factor / den, 3),
        "frames": int(out.get("nb_read_packets") or 0), "mb": round(dst.stat().st_size / 1e6, 1),
        "source": str(source),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake in-between frames into a clip (HAP, same duration)")
    parser.add_argument("clip")
    parser.add_argument("--factor", type=int, default=4, choices=FACTORS)
    parser.add_argument("-o", "--output", help="default: <clip>_smooth<factor>x.mov beside it")
    args = parser.parse_args()
    src = Path(args.clip)
    dst = Path(args.output) if args.output else src.with_name(f"{src.stem}_smooth{args.factor}x.mov")
    print(smooth_clip(src, dst, args.factor))


if __name__ == "__main__":
    main()
