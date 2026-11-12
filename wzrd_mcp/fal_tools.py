"""FAL API tool wrappers for the WZRD MCP server: the Kling image→video tools.

(Nano Banana images go to Google directly — see `google_tools.py`.)

Each tool submits work to FAL's queue (`fal_client.submit`, then polls the
handle with `handle.get`, both in asyncio.to_thread so the MCP event loop is
never blocked) and retries rate limits and 5xx with exponential backoff.

File flow is local-first: results are downloaded straight into the media
library (`library.output_path`) and returned as local paths. Inputs may be local
paths — FAL's workers can't read this disk, so a local input is pushed to
*FAL's own* CDN via `fal_client.upload_file` just in time. That upload is the
one unavoidable outbound copy, and it is ephemeral.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional
from urllib.parse import urlparse

import fal_client
from fastmcp import Context
from fastmcp.exceptions import ToolError

from . import jobs, library, netwait, project, provenance
from ._keepalive import with_keepalive
from .file_io import resolve_input_async
from .media_tools import attach_clip
from ._log import log_progress
from .server import tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Retry helpers
# ---------------------------------------------------------------------------
_MAX_RETRIES = 3
_INITIAL_DELAY = 1.0
_FAL_HOST = "queue.fal.run"
# A request not done by then is stalled: cancelled and submitted again, up to _STALL_SUBMITS jobs.
# hub.log, 2026-11-12: Kling v2.5 (14 renders) p50 107 s, max 192 s.
_STALL_S = 360.0
_STALL_SUBMITS = 2


def _is_retryable(error: Exception) -> bool:
    msg = str(error).lower()
    if any(k in msg for k in ("429", "rate limit", "too many requests")):
        return True
    if any(str(c) in msg for c in range(500, 600)):
        return True
    return False  # connection problems were already sat out by `netwait`: never re-submit for those


def _user_error(error: Exception) -> str:
    msg = str(error).lower()
    if "429" in msg or "rate limit" in msg:
        return "FAL rate limit reached. Please try again later."
    if "401" in msg or "unauthorized" in msg:
        return "FAL authentication error. Check FAL_KEY."
    if "403" in msg or "forbidden" in msg:
        return "FAL access denied. Check API permissions."
    if any(str(c) in msg for c in range(500, 600)):
        return "FAL server error. Please try again later."
    if "timeout" in msg:
        return "FAL request timed out. Please try again."
    return str(error)


async def _retrying(op, what: str, endpoint: str, tool_name: str):
    """Run *op* (a coroutine factory), retrying a rate limit or 5xx with exponential backoff."""
    delay = _INITIAL_DELAY
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return await op()
        except Exception as exc:
            logger.warning("FAL %s to %s failed (attempt %d/%d): %s",
                           what, endpoint, attempt + 1, _MAX_RETRIES + 1, exc)
            if tool_name:
                log_progress(tool_name, f"FAL {what} attempt {attempt + 1} failed: {exc}")
            if not (_is_retryable(exc) and attempt < _MAX_RETRIES):
                raise ValueError(_user_error(exc))
            if tool_name:
                log_progress(tool_name, f"Retrying in {delay:.0f}s...")
            await asyncio.sleep(delay)
            delay *= 2


async def _fal_subscribe(
    endpoint: str, args: dict, tool_name: str = "", ctx: Optional[Context] = None,
) -> dict:
    """Submit to FAL's queue, then wait for that request, in threads, retrying rate limits and 5xx.

    The submit and the wait retry separately: once FAL accepted the request, an error (a lost
    connection, a 5xx, a rate limit) only asks for that request's result again, never submits a
    second paid job. When *ctx* is provided, `with_keepalive` pings it while the job runs so the
    MCP client connection doesn't time out during long FAL jobs.
    """
    if not os.getenv("FAL_KEY"):
        raise ValueError("FAL_KEY environment variable is not set")
    name = tool_name or "fal"

    async def submit():
        if tool_name:
            log_progress(tool_name, f"Submitting to FAL ({endpoint})...")
        return await netwait.through_outages(
            lambda: asyncio.to_thread(fal_client.submit, endpoint, arguments=args), host=_FAL_HOST, tool=name,
        )

    for _ in range(_STALL_SUBMITS):
        # submit + get (not subscribe): the request id is known up front, so a cancel can stop the remote side (H2).
        handle = await _retrying(submit, "submit", endpoint, tool_name)
        jobs.set_remote(jobs.remote_ref("fal", endpoint, handle.request_id),
                        lambda h=handle: asyncio.to_thread(h.cancel))

        # FAL keeps rendering this request whatever happens here: poll it again until the network returns.
        def poll(h=handle):
            return netwait.through_outages(lambda: asyncio.to_thread(h.get), host=_FAL_HOST, tool=name, free=True)

        try:
            return await with_keepalive(
                asyncio.wait_for(_retrying(poll, "poll", endpoint, tool_name), _STALL_S), ctx, "FAL",
            )
        except TimeoutError:
            log_progress(name, f"FAL request {handle.request_id} not done after {_STALL_S:.0f}s; cancelling, re-submitting...")
            try:
                await asyncio.to_thread(handle.cancel)
            except Exception as exc:  # noqa: BLE001 — a failed cancel must not stop the re-submit
                logger.warning("FAL cancel of %s failed: %s", handle.request_id, exc)
    raise ToolError(f"FAL {endpoint}: {_STALL_SUBMITS} requests in a row stalled past {_STALL_S:.0f}s; try again later")


def _extract_urls(result: dict) -> list[str]:
    """Pull output URLs from common FAL response shapes."""
    urls: list[str] = []
    if not isinstance(result, dict):
        return urls
    # images: [{url: ...}, ...]
    if "images" in result and isinstance(result["images"], list):
        for item in result["images"]:
            if isinstance(item, dict) and "url" in item:
                urls.append(item["url"])
    # video: {url: ...}
    elif "video" in result and isinstance(result["video"], dict):
        if "url" in result["video"]:
            urls.append(result["video"]["url"])
    # direct url
    elif "url" in result:
        urls.append(result["url"])
    return urls


# ---------------------------------------------------------------------------
# Local file -> FAL-visible URL
# ---------------------------------------------------------------------------
async def _to_fal_url(value: Optional[str]) -> Optional[str]:
    """Make *value* fetchable by FAL's workers.

    Passes http(s) URLs through untouched. Anything else — a local path, a
    base64/data blob — is materialised locally and uploaded to FAL's CDN.
    """
    if not value or value.startswith(("http://", "https://")):
        return value

    try:
        local = await resolve_input_async(value)
    except FileNotFoundError:
        raise ToolError(f"input is neither a URL nor a file on this machine: {value}")
    return await netwait.through_outages(
        lambda: asyncio.to_thread(fal_client.upload_file, local), host=_FAL_HOST, tool="fal upload",
        free=True, budget_s=netwait.SEND_BUDGET_S,
    )


async def _download(url: str, dest: str, tool_name: str) -> str:
    """A finished, paid result: keep trying through an outage (each try overwrites *dest*)."""
    return await netwait.through_outages(
        lambda: project.download_async(url, dest=dest), host=urlparse(url).hostname or _FAL_HOST,
        tool=tool_name, free=True,
    )


async def _to_fal_urls(values: list[Optional[str]]) -> list[Optional[str]]:
    """`_to_fal_url` across a list, uploading any local inputs concurrently."""
    return list(await asyncio.gather(*(_to_fal_url(v) for v in values)))


# FAL list prices (fal.ai model pages, 2026-10-10).
_KLING_V25_5S = 0.35
_KLING_V25_PER_EXTRA_S = 0.07
_KLING_V3_PER_S = 0.084
_KLING_V3_PER_S_AUDIO = 0.126


def _kling_v25_estimate(args: dict) -> float:
    return _KLING_V25_5S + _KLING_V25_PER_EXTRA_S * max(0, int(args.get("duration") or 5) - 5)


def _kling_v3_estimate(args: dict) -> float:
    rate = _KLING_V3_PER_S_AUDIO if args.get("generate_audio") else _KLING_V3_PER_S
    return int(args.get("duration") or 5) * rate


jobs.ESTIMATORS["kling_v25_image_to_video"] = _kling_v25_estimate
jobs.ESTIMATORS["kling_v3_image_to_video"] = _kling_v3_estimate


def _with_cost(result: dict, usd: float, endpoint: str, region_info: dict) -> dict:
    """Attach the provenance (cost on the video, model, region) `logged_tool` writes."""
    video = os.path.realpath(result["output_video"])
    result["_provenance"] = {"paid": True, "est_usd": {video: usd},
                             "args": {"model": endpoint}, **region_info}
    return result


def _nearest_aspect(image: str, choices: tuple[str, ...]) -> str:
    """The choice nearest a local image's aspect (log-ratio); first choice for URLs.

    A video model forced to a far-off aspect crops or squashes its start frame;
    the nearest one keeps a tall region's keyframe tall.
    """
    import math

    from wzrd.utils import load_upright

    path = os.path.expanduser(image)
    if not os.path.isfile(path):
        return choices[0]
    w, h = load_upright(path).size  # as shot: an iPhone portrait is tall

    def ratio(c: str) -> float:
        a, b = c.split(":")
        return float(a) / float(b)

    return min(choices, key=lambda c: abs(math.log((w / h) / ratio(c))))


# ---------------------------------------------------------------------------
# Common FAL tool pipeline
# ---------------------------------------------------------------------------
async def _run_fal_tool(
    tool_name: str,
    endpoint: str,
    fal_args: dict,
    response_info: dict,
    ctx: Optional[Context] = None,
) -> dict:
    """Run a FAL endpoint and download the resulting video into the media library.

    Args:
        tool_name: Name for logging.
        endpoint: FAL endpoint path (e.g. "fal-ai/kling-video/v3/...").
        fal_args: Arguments dict sent to FAL.
        response_info: Extra metadata included in the response "info" dict.
        ctx: Optional MCP context for progress reporting.
    """
    result = await _fal_subscribe(endpoint, fal_args, tool_name=tool_name, ctx=ctx)

    urls = _extract_urls(result)
    if not urls:
        raise ToolError("No video URL(s) in FAL response")

    log_progress(tool_name, "Downloading video from FAL...")
    dest = library.output_path(tool_name, ".mp4")
    path = await _download(urls[0], dest, tool_name)
    return {"output_video": path, "info": response_info}


# ---------------------------------------------------------------------------
# Tool: Kling v2.5 Turbo Pro Image-to-Video
# ---------------------------------------------------------------------------
@tool(title="Image to video (Kling v2.5)", tags={"generate", "video"}, open_world=True,
      render=True)
async def kling_v25_image_to_video(
    prompt: str,
    image_url: str,
    duration: str = "5",
    tail_image_url: Optional[str] = None,
    negative_prompt: str = "blur, distort, and low quality",
    cfg_scale: float = 0.5,
    region: Optional[str] = None,
    allow_over_cap: bool = False,
    playable: bool = True,
    ctx: Optional[Context] = None,
) -> dict:
    """Animate a start frame (optionally into an end frame) as a 5 or 10 s video with Kling v2.5 Turbo Pro via FAL.

    Which video model to use, and how to prompt one for projection: skill
    `video-prompting`.

    Args:
        prompt: Text description of the desired video motion and content.
        image_url: URL *or local file path* of the image to use as the first frame.
        duration: Video length in seconds. Choices: "5" or "10".
        tail_image_url: Optional URL or local path of an image for the last frame (start→end transition).
        negative_prompt: Things to avoid in the generation.
        cfg_scale: Guidance scale 0.0-1.0. Lower = more creative, higher = closer to prompt.
        region: Optional target this output is made for: a region id (e.g. "pillar_left") or "group:<group id>" (several regions as one surface). Recorded in the render's record with that target's box (resolved against the open show).
        allow_over_cap: Only after Xander OKs it: run even though it takes the project past its spend cap.
        playable: Also write the engine-playable clip (DXV) beside the mp4 (`clip` in the result; same render id) — default true.
    """
    region_info = provenance.region_meta(region) if region else {}
    usd = _kling_v25_estimate({"duration": duration})
    provenance.check_spend(usd, allow_over_cap)
    image_url, tail_image_url = await _to_fal_urls([image_url, tail_image_url])

    fal_args = {
        "prompt": prompt,
        "image_url": image_url,
        "duration": duration,
        "negative_prompt": negative_prompt,
        "cfg_scale": cfg_scale,
    }
    if tail_image_url:
        fal_args["tail_image_url"] = tail_image_url

    endpoint = "fal-ai/kling-video/v2.5-turbo/pro/image-to-video"
    result = await _run_fal_tool(
        "kling_v25_image_to_video", endpoint, fal_args,
        response_info={"duration": duration}, ctx=ctx,
    )
    return await attach_clip(_with_cost(result, usd, endpoint, region_info), "output_video", playable)


# ---------------------------------------------------------------------------
# Tool: Kling v3 Image-to-Video
# ---------------------------------------------------------------------------
@tool(title="Image to video (Kling v3)", tags={"generate", "video"}, open_world=True,
      render=True)
async def kling_v3_image_to_video(
    prompt: str,
    image_url: str,
    duration: str = "5",
    generate_audio: bool = False,
    tail_image_url: Optional[str] = None,
    negative_prompt: str = "blur, distort, and low quality",
    cfg_scale: float = 0.5,
    aspect_ratio: Optional[str] = None,
    region: Optional[str] = None,
    allow_over_cap: bool = False,
    playable: bool = True,
    ctx: Optional[Context] = None,
) -> dict:
    """Generate a 3-15 second video from a starting image using Kling v3.0 Standard via FAL.

    Optional native audio. Which video model to use, and how to prompt one for
    projection: skill `video-prompting`.

    Args:
        prompt: Text description of the desired video motion and content.
        image_url: URL *or local file path* of the image to use as the first frame.
        duration: Video length in seconds. Choices: "3" through "15".
        generate_audio: Generate native audio for the video (Chinese/English). Increases cost ~50%.
        tail_image_url: Optional URL or local path of an image for the last frame (start→end transition).
        negative_prompt: Things to avoid in the generation.
        cfg_scale: Guidance scale 0.0-1.0. Lower = more creative, higher = closer to prompt.
        aspect_ratio: "16:9", "9:16" or "1:1". Default: the one nearest the start image's aspect.
        region: Optional target this output is made for: a region id (e.g. "pillar_left") or "group:<group id>" (several regions as one surface). Recorded in the render's record with that target's box (resolved against the open show).
        allow_over_cap: Only after Xander OKs it: run even though it takes the project past its spend cap.
        playable: Also write the engine-playable clip (DXV) beside the mp4 (`clip` in the result; same render id) — default true.
    """
    region_info = provenance.region_meta(region) if region else {}
    usd = _kling_v3_estimate({"duration": duration, "generate_audio": generate_audio})
    provenance.check_spend(usd, allow_over_cap)
    aspect_ratio = aspect_ratio or _nearest_aspect(image_url, ("16:9", "9:16", "1:1"))
    image_url, tail_image_url = await _to_fal_urls([image_url, tail_image_url])

    fal_args = {
        "prompt": prompt,
        "start_image_url": image_url,
        "duration": duration,
        "generate_audio": generate_audio,
        "negative_prompt": negative_prompt,
        "cfg_scale": cfg_scale,
        "aspect_ratio": aspect_ratio,
    }
    if tail_image_url:
        fal_args["end_image_url"] = tail_image_url

    endpoint = "fal-ai/kling-video/v3/standard/image-to-video"
    result = await _run_fal_tool(
        "kling_v3_image_to_video", endpoint, fal_args,
        response_info={"duration": duration, "aspect_ratio": aspect_ratio}, ctx=ctx,
    )
    return await attach_clip(_with_cost(result, usd, endpoint, region_info), "output_video", playable)
