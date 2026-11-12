"""Pika API tool wrappers for the WZRD MCP server: Pika H3 Flex image→video.

Pika's media API is plain async REST (https://dev.pika.art/llms.txt): submit a
job, poll it until `completed` / `failed`, download `output.video.url`. Local
inputs go up through Pika's presigned uploads (`POST /v1/media/uploads`, then a
PUT of the bytes) because Pika's workers can't read this disk.

The submit carries an `Idempotency-Key`, so `netwait` re-sending it after a
dropped connection replays the same job instead of paying for a second one. A
failed job replays on its key too, so a retryable failure (rate limit, provider
unavailable) re-submits with a fresh key.
"""

from __future__ import annotations

import asyncio
import mimetypes
import os
import time
import uuid
from typing import Optional

import httpx
from fastmcp import Context
from fastmcp.exceptions import ToolError

from . import jobs, library, netwait, project, provenance
from ._keepalive import with_keepalive
from ._log import log_progress
from .fal_tools import _nearest_aspect
from .file_io import resolve_input_async
from .media_tools import attach_clip
from .server import tool

_API = "https://api.dev.pika.art"
_HOST = "api.dev.pika.art"
_POLL_S = 4.0
_MAX_SUBMITS = 3  # fresh-key re-submits after a retryable failed job or a stalled one
# A job not done by then is stalled on Pika's side: submitted again under a fresh key. hub.log,
# 2026-11-12, 334 renders: p90 32 s, every one but two ≤ 105 s. Pika has no cancel, so the stalled
# job may still finish and bill; that beats an idea waiting up to the tool's 25-min timeout.
_STALL_S = 150.0
_RETRYABLE = {"rate_limited", "provider_unavailable", "admission_suspended"}
_UPLOAD_TYPES = {"image/jpeg", "image/png", "image/webp"}

# Pika list prices, USD per output second (dev.pika.art/llms/pika/pika-h3-flex/image-to-video, 2026-11-03).
_H3_PER_S = {"480p": 0.01, "768p": 0.02, "1080p": 0.035, "2k": 0.04, "4k": 0.08}
_H3_ASPECTS = ("16:9", "21:9", "3:2", "4:3", "5:4", "1:1", "4:5", "3:4", "2:3", "9:16", "9:21")


def _h3_estimate(args: dict) -> float:
    return int(args.get("duration") or 5) * _H3_PER_S.get(args.get("resolution") or "768p", 0.02)


jobs.ESTIMATORS["pika_h3_image_to_video"] = _h3_estimate

# The prepaid balance, checked before each submit, so a batch the account can't cover is refused up front
# instead of failing job by job. `_inflight_usd`: this hub's Pika renders not settled yet (a parallel batch
# reads one balance). `_free_today`: today's free renders left, as the last submit reported (Pika omits it once
# they're gone) — while some are left, an empty balance doesn't refuse.
_inflight_usd = 0.0
_free_today: tuple[float, int] = (0.0, 0)  # (jobs.today_start(), renders left)
_BALANCE_TIMEOUT_S = 5.0


async def _balance_usd(client: httpx.AsyncClient) -> Optional[float]:
    """Pika's prepaid + credit balance (`GET /billing/balance`, free), or None when it doesn't answer."""
    try:
        r = await client.get(f"{_API}/billing/balance", headers=_headers(), timeout=_BALANCE_TIMEOUT_S)
        b = r.json() if r.status_code == 200 else {}
        micro = b.get("balance_micro_usd")
        return None if micro is None else micro / 1_000_000
    except (httpx.HTTPError, ValueError):
        return None


def _check_balance(balance: Optional[float], est: float) -> None:
    """Refuse a render the balance can't cover (with what's in flight). Never refuses on an unknown balance."""
    if balance is None:
        return
    day, left = _free_today
    if day == jobs.today_start() and left > 0:
        return
    if balance < _inflight_usd + est:
        flight = f" with ~${_inflight_usd:.2f} of Pika renders in flight" if _inflight_usd else ""
        raise ToolError(f"Pika balance too low: ${balance:.2f} left{flight}, this render costs ~${est:.2f}. "
                        "Ask Xander to top up at https://dev.pika.art/billing, or use kling_v25_image_to_video.")


def _headers() -> dict:
    key = os.getenv("PIKA_API_KEY")
    if not key:
        raise ToolError("PIKA_API_KEY is not set (add it to WZRD's .env)")
    return {"X-API-Key": key}


def _error(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return f"Pika HTTP {resp.status_code}: {resp.text[:300]}"
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return f"Pika {err.get('code')}: {err.get('message')}"
    return f"Pika HTTP {resp.status_code}: {body.get('message') if isinstance(body, dict) else body}"


async def _to_pika_url(client: httpx.AsyncClient, value: Optional[str]) -> Optional[str]:
    """Make *value* fetchable by Pika: URLs pass through, local files go up a presigned upload."""
    if not value or value.startswith(("http://", "https://")):
        return value
    try:
        local = await resolve_input_async(value)
    except FileNotFoundError:
        raise ToolError(f"input is neither a URL nor a file on this machine: {value}")
    ctype = mimetypes.guess_type(local)[0] or ""
    if ctype not in _UPLOAD_TYPES:  # Pika takes static JPEG / PNG / WebP only
        from wzrd.utils import load_upright

        png = local + ".pika.png"
        await asyncio.to_thread(lambda: load_upright(local).convert("RGB").save(png))
        local, ctype = png, "image/png"
    data = await asyncio.to_thread(lambda: open(local, "rb").read())

    async def send() -> str:
        r = await client.post(f"{_API}/v1/media/uploads", headers=_headers(),
                              json={"content_type": ctype, "size_bytes": len(data)})
        if r.status_code >= 400:
            raise ToolError(f"upload of {value}: {_error(r)}")
        slot = r.json()
        put = await client.put(slot["upload_url"], headers=slot.get("headers") or {}, content=data)
        if put.status_code >= 400:
            raise ToolError(f"upload of {value}: storage HTTP {put.status_code}")
        return slot["url"]

    return await netwait.through_outages(send, host=_HOST, tool="pika upload", free=True,
                                         budget_s=netwait.SEND_BUDGET_S)


async def _run_job(client: httpx.AsyncClient, path: str, body: dict, tool_name: str,
                   ctx: Optional[Context]) -> dict:
    """Submit to `/v1/media/<path>` and poll to a completed job; returns the job object."""
    delay = 5.0
    for attempt in range(_MAX_SUBMITS):
        key = str(uuid.uuid4())

        async def submit() -> httpx.Response:
            return await client.post(f"{_API}/v1/media/{path}", json=body,
                                     headers={**_headers(), "Idempotency-Key": key})

        log_progress(tool_name, f"Submitting to Pika ({path})...")
        resp = await netwait.through_outages(submit, host=_HOST, tool=tool_name)
        job = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        if resp.status_code >= 400 and not job.get("id"):
            raise ToolError(_error(resp))  # request-level: auth, schema — never retry unchanged

        jid = job["id"]
        jobs.set_remote(jobs.remote_ref("pika", path, jid))  # Pika has no cancel: a cancel just stops waiting
        # `remaining_today` is only on the submit response (null when polled): keep it.
        free = job.get("free_generation")
        global _free_today
        _free_today = (jobs.today_start(), int((free or {}).get("remaining_today") or 0))

        async def poll() -> dict:
            j, t0 = job, time.monotonic()
            while j.get("status") not in ("completed", "failed"):
                if time.monotonic() - t0 > _STALL_S:
                    return j  # stalled: the caller re-submits
                await asyncio.sleep(_POLL_S)
                r = await netwait.through_outages(
                    lambda: client.get(f"{_API}/v1/media/jobs/{jid}", headers=_headers()),
                    host=_HOST, tool=tool_name, free=True,
                )
                if r.status_code >= 400:
                    raise ToolError(_error(r))
                j = r.json()
            return j

        job = await with_keepalive(poll(), ctx, "Pika")
        if job.get("status") not in ("completed", "failed"):
            if attempt < _MAX_SUBMITS - 1:
                log_progress(tool_name, f"Pika job still {job.get('status')} after {_STALL_S:.0f}s; re-submitting...")
                continue
            raise ToolError(f"Pika: {_MAX_SUBMITS} jobs in a row stalled past {_STALL_S:.0f}s; try again later")
        if job["status"] == "completed":
            if free:
                job["free_generation"] = free
            return job
        err = job.get("error") or {}
        code = err.get("code", "provider_error")
        if code == "insufficient_balance":
            raise ToolError("Pika balance too low for this render: top up at https://dev.pika.art/billing")
        if code in _RETRYABLE and attempt < _MAX_SUBMITS - 1:
            log_progress(tool_name, f"Pika {code}; re-submitting in {delay:.0f}s...")
            await asyncio.sleep(delay)
            delay *= 2
            continue
        raise ToolError(f"Pika {code}: {err.get('message')}")
    raise ToolError("Pika: out of retries")


def _charged_usd(job: dict, fallback: float) -> float:
    billing = job.get("billing") or {}
    if billing.get("state") == "settled" and billing.get("charge_micro_usd") is not None:
        return billing["charge_micro_usd"] / 1_000_000
    return fallback


# ---------------------------------------------------------------------------
# Tool: Pika H3 Flex Image-to-Video
# ---------------------------------------------------------------------------
@tool(title="Image to video (Pika H3 Flex)", tags={"generate", "video"}, open_world=True,
      render=True)
async def pika_h3_image_to_video(
    prompt: str,
    image_url: Optional[str] = None,
    duration: int = 5,
    tail_image_url: Optional[str] = None,
    resolution: str = "768p",
    aspect_ratio: Optional[str] = None,
    seed: int = 0,
    rewrite: bool = False,
    region: Optional[str] = None,
    allow_over_cap: bool = False,
    playable: bool = True,
    ctx: Optional[Context] = None,
) -> dict:
    """Animate a start frame, into an end frame, or toward an end frame alone, as a 3-15 s video with Pika H3 Flex via the Pika API.

    Cost is what Pika settles: the day's first few renders are free ($0 in `jobs`, `info.free_left_today` counts
    them down); one the Pika balance can't cover is refused before it's sent (`info.balance_left_usd`).

    The mp4 carries generated audio; the playable clip keeps it (the engine plays no sound yet). Which video
    model to use, and how to prompt one for projection: skill `video-prompting`.

    Args:
        prompt: Text description of the desired video motion and content (up to 8000 chars).
        image_url: URL *or local file path* of the image to use as the first frame. Give this, `tail_image_url`, or both.
        duration: Video length in whole seconds, 3-15.
        tail_image_url: URL or local path of an image for the last frame: a start→end transition, or alone the video builds toward it.
        resolution: "480p" or "768p" (native), or "1080p" / "2k" / "4k" (made at 768p, then upscaled).
        aspect_ratio: "16:9", "21:9", "3:2", "4:3", "5:4", "1:1", "4:5", "3:4", "2:3", "9:16" or "9:21". Default: the one nearest the first given keyframe's aspect. Keyframes are resized and center-cropped to it.
        seed: Generation seed; another seed gives another take of the same call.
        rewrite: Let Pika rewrite the prompt first. Off by default: the rewrite makes it cinematic and can add camera moves, which a projection clip must not have.
        region: Optional target this output is made for: a region id (e.g. "pillar_left") or "group:<group id>" (several regions as one surface). Recorded in the render's record with that target's box (resolved against the open show).
        allow_over_cap: Only after Xander OKs it: run even though it takes the project past its spend cap.
        playable: Also write the engine-playable clip (DXV) beside the mp4 (`clip` in the result; same render id) — default true.
    """
    if not 3 <= int(duration) <= 15:
        raise ToolError("duration must be 3-15 seconds")
    if not (image_url or tail_image_url):
        raise ToolError("give image_url, tail_image_url, or both")
    if resolution not in _H3_PER_S:
        raise ToolError(f"resolution must be one of {sorted(_H3_PER_S)}")
    region_info = provenance.region_meta(region) if region else {}
    est = _h3_estimate({"duration": duration, "resolution": resolution})
    provenance.check_spend(est, allow_over_cap)
    aspect_ratio = aspect_ratio or _nearest_aspect(image_url or tail_image_url, _H3_ASPECTS)

    tool_name, path = "pika_h3_image_to_video", "pika/pika-h3-flex/image-to-video"
    global _inflight_usd
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        balance = await _balance_usd(client)
        _check_balance(balance, est)
        _inflight_usd += est
        try:
            image, last = await asyncio.gather(_to_pika_url(client, image_url),
                                               _to_pika_url(client, tail_image_url))
            body = {"prompt": prompt, "duration": int(duration), "resolution": resolution,
                    "aspect_ratio": aspect_ratio, "seed": int(seed), "rewrite": rewrite}
            if image:
                body["image"] = image
            if last:
                body["last_frame_image"] = last
            job = await _run_job(client, path, body, tool_name, ctx)
        finally:
            _inflight_usd -= est

    url = ((job.get("output") or {}).get("video") or {}).get("url")
    if not url:
        raise ToolError("No video URL in the completed Pika job")
    log_progress(tool_name, "Downloading video from Pika...")
    video = await netwait.through_outages(
        lambda: project.download_async(url, dest=library.output_path(tool_name, ".mp4")),
        host=_HOST, tool=tool_name, free=True,
    )
    video = os.path.realpath(video)
    usd = _charged_usd(job, est)
    result = {
        "output_video": video,
        "info": {"duration": int(duration), "resolution": resolution, "aspect_ratio": aspect_ratio,
                 "pika_job": job["id"], "charged_usd": round(usd, 4),
                 **({"balance_left_usd": round(balance - usd, 2)} if balance is not None else {}),
                 **({"free_left_today": job["free_generation"].get("remaining_today")}
                    if job.get("free_generation") else {})},
        "_provenance": {"paid": True, "est_usd": {video: usd},
                        "args": {"model": path}, **region_info},
    }
    return await attach_clip(result, "output_video", playable)
