"""File I/O: resolve a tool's input (URL, base64, data URI or local path) to a
local file. `resolve_input()` is the input side of every tool; outputs go
through `project.py` / `library.py`, which keep results on local disk.
"""

from __future__ import annotations

import asyncio
import base64
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastmcp.exceptions import ToolError

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class InputNotFound(ToolError, FileNotFoundError):
    """A tool's input is neither a URL nor a file here: the caller's mistake, so a
    `ToolError` (not a crash entry); still a `FileNotFoundError` for plain callers."""


def resolve_input(url_or_path: str, suffix: str = "") -> str:
    """URL → download to tmp file.  Base64 → decode to tmp file.  Local path → validate.

    Photos then come back upright: a HEIC, or a photo carrying an EXIF
    rotation tag, is replaced by a decoded, rotated temp copy
    (`wzrd.utils.upright_copy`) — so every tool, PIL- or OpenCV-based, sees
    an iPhone shot the way it was taken. Other files pass through.
    """
    from wzrd.utils import upright_copy

    if url_or_path.startswith(("http://", "https://")):
        return upright_copy(_download(url_or_path, suffix))
    if url_or_path.startswith("base64:"):
        return upright_copy(_decode_base64(url_or_path[7:], suffix))
    if url_or_path.startswith("data:"):
        # data:image/png;base64,iVBOR...
        _, encoded = url_or_path.split(",", 1)
        return upright_copy(_decode_base64(encoded, suffix))
    path = Path(url_or_path).expanduser().resolve()
    if not path.exists():
        raise InputNotFound(f"input is neither a URL nor a file on this machine: {url_or_path}")
    return upright_copy(path)


# ---------------------------------------------------------------------------
# Async wrappers (offload blocking I/O to threads)
# ---------------------------------------------------------------------------


async def resolve_input_async(url_or_path: str, suffix: str = "") -> str:
    """Async version of resolve_input — offloads downloads/decoding to a thread."""
    return await asyncio.to_thread(resolve_input, url_or_path, suffix)


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------


def _decode_base64(encoded: str, suffix: str = "") -> str:
    data = base64.b64decode(encoded)
    if not suffix:
        suffix = _guess_ext(data)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.close()
    return tmp.name


def _download(url: str, suffix: str = "") -> str:
    if not suffix:
        url_path = urlparse(url).path
        if "." in Path(url_path).name:
            suffix = Path(url_path).suffix

    with httpx.Client(follow_redirects=True, timeout=120) as client:
        resp = client.get(url)
        resp.raise_for_status()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(resp.content)
    tmp.close()
    return tmp.name


def _guess_ext(data: bytes) -> str:
    """Guess file extension from magic bytes."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[4:12] == b"ftypmp4" or data[4:12] == b"ftypisom":
        return ".mp4"
    return ""
