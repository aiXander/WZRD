"""Google API tool wrappers for the WZRD MCP server: Nano Banana 3 images.

Calls Google directly with the `google-genai` SDK — reference images go inline
in the request as bytes (no upload step, no queue polling) and the result lands
in the media library (`library.output_path`) as a local path.

Backend: the Gemini API (`GEMINI_API_KEY`) first; Vertex AI (`VERTEX_API_KEY`)
only when the Gemini key is unset. Keys are always passed explicitly — the SDK's
own env auto-detection would let a stray `GOOGLE_API_KEY` silently win.
"""

from __future__ import annotations

import asyncio
import functools
import io
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError
from PIL import Image

if TYPE_CHECKING:  # the SDK itself loads on first use (~0.1 s off every hub start)
    from google import genai
    from google.genai import types

from . import jobs, library, netwait, project, provenance
from ._keepalive import with_keepalive
from ._log import log_progress
from .file_io import resolve_input_async
from .server import tool

# Runs Nano Banana 3 (Xander's call, 2026-12-09: better than 2.1 in every
# respect, same token prices, ~6-8 s at 1K). Before it: Nano Banana 2.1, which
# beat Nano Banana Pro in a blind WZRD shootout (scripts/fal_shootout.py) and
# moved from FAL to Google direct (scripts/google_nb_probe.py). It renders at
# slightly different native sizes than the canvas grid; `wzrd.utils.uncrop_to_size`
# maps them back (NANO_BANANA_SIZES). The tool name is model-agnostic so the
# next swap is _MODEL.
_MODEL = "gemini-nano-banana-3"

_MAX_REFS = 14
_REF_MAX_SIDE = 2048  # larger refs are shrunk in memory: payload size costs latency
_FILTER_RETRIES = 2
# One request's cap, per resolution. A request that passes it is treated as a hang: dropped and sent
# again (netwait: up to MAX_RESENDS while the network is up). A crowd idea waits on it, so no looser
# than the slowest real renders: Nano Banana 3 has slow spells. At 60 s (sized on 2.1), 24 of its
# 363 1K renders were cut off while 24 others finished at 50-59 s, and one job lost all four tries
# (2026-12-25). Real hangs ran 200-370 s. No 4K data yet: a guess.
_ATTEMPT_TIMEOUT_S = {"1K": 120, "2K": 180, "4K": 300}
_HOSTS = {"gemini": "generativelanguage.googleapis.com", "vertex": "aiplatform.googleapis.com"}

# Finish/block reasons that mean "a content filter fired". Often flaky, so retried.
_FILTER_REASONS = {
    "SAFETY", "IMAGE_SAFETY", "PROHIBITED_CONTENT", "IMAGE_PROHIBITED_CONTENT",
    "BLOCKLIST", "SPII",
}

# USD per 1M tokens (Google list price, standard tier; 2.1 and 3 alike, checked 2026-12-09).
_USD_PER_M_INPUT = 1.50
_USD_PER_M_TEXT_OUT = 7.50  # text + thought tokens
_USD_PER_M_IMAGE_OUT = 30.0
# Pre-call estimate for the spend cap (the real cost comes from usage after).
_USD_PER_IMAGE = {"1K": 0.034, "2K": 0.050, "4K": 0.113}
_USD_PER_REF = 0.002


class _NoImage(Exception):
    """The response carried no final image; *reason* is the filter/finish reason."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class _NoImageError(ToolError):
    """An image that never came: every attempt answered without one. *spent* = what those answers cost."""

    def __init__(self, message: str, spent: float):
        super().__init__(message)
        self.spent = spent


@functools.cache
def _client() -> tuple[genai.Client, str]:
    """(client, backend name). Gemini API key first, Vertex as the fallback."""
    from google import genai
    from google.genai import types
    # The SDK retries 408/429/5xx with backoff; connection failures are ours (`netwait`, its aiohttp
    # path only retries a failed connect once). Without a timeout, a socket that died silently
    # (wifi dropped mid-request) would hang the job forever. Each call sets its own, tighter
    # timeout for its resolution (`nano_banana`); this one is the backstop.
    http = types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=4), timeout=max(_ATTEMPT_TIMEOUT_S.values()) * 1000,
    )
    if key := os.getenv("GEMINI_API_KEY"):
        return genai.Client(api_key=key, http_options=http), "gemini"
    if key := os.getenv("VERTEX_API_KEY"):
        # Both project and location="global" are required: no location → 404
        # (us-central1), no project → 403.
        project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not project_id:
            raise ToolError("VERTEX_API_KEY needs GOOGLE_CLOUD_PROJECT (your Google Cloud project id) in .env")
        return genai.Client(
            vertexai=True, api_key=key, project=project_id, location="global",
            http_options=http,
        ), "vertex"
    raise ToolError("No Google key: set GEMINI_API_KEY (preferred) or VERTEX_API_KEY in .env")


def _load_ref(path: str) -> types.Blob:
    """Read one reference image; shrink + re-encode to JPEG if it's oversized
    or in a format Google doesn't take. Never writes the re-encoded copy."""
    from google.genai import types

    with open(path, "rb") as f:
        data = f.read()
    img = Image.open(io.BytesIO(data))
    fmt = (img.format or "").upper()
    if max(img.size) <= _REF_MAX_SIDE and fmt in ("JPEG", "PNG", "WEBP"):
        return types.Blob(mime_type=f"image/{fmt.lower()}", data=data)
    img.thumbnail((_REF_MAX_SIDE, _REF_MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=92)
    return types.Blob(mime_type="image/jpeg", data=buf.getvalue())


def _sent_aspect(aspect_ratio: str, image_1: Optional[str]) -> str:
    """The aspect to ask Google for. An explicit one that image_1 already has (within
    `ASPECT_RATIO_TOLERANCE`, e.g. "16:9" with a 1376x768 canvas surface) goes as "auto".
    Nano Banana 3 squeezes a reference into its own native size (16:9: 1344x756) instead of
    cover-cropping it, and no uncrop undoes a squeeze (5.7 px off at the edges, 2026-12-09);
    "auto" keeps image_1's own aspect, which maps back within 1 px."""
    if aspect_ratio == "auto" or not image_1:
        return aspect_ratio
    from wzrd.utils import aspect_ratios_match

    try:
        w, h = (float(n) for n in aspect_ratio.split(":"))
    except ValueError:
        return aspect_ratio  # Google names the bad value
    with Image.open(image_1) as im:
        return "auto" if aspect_ratios_match(im.width / im.height, w / h) else aspect_ratio


async def _contents(prompt: str, paths: list[str]) -> list[types.Part]:
    """`image_1:` label + image part per ref (1-based — the model's own text
    numbers inputs from 0, so the explicit labels matter), prompt last."""
    from google.genai import types

    blobs = await asyncio.gather(*(asyncio.to_thread(_load_ref, p) for p in paths))
    parts: list[types.Part] = []
    for i, blob in enumerate(blobs, 1):
        parts += [types.Part(text=f"image_{i}:"), types.Part(inline_data=blob)]
    return parts + [types.Part(text=prompt)]


def _final_image(resp: types.GenerateContentResponse) -> types.Blob:
    """The last non-thought image part. Vertex at `medium` thinking emits a
    draft image (flagged `thought`) before the final — drafts are skipped."""
    cand = (resp.candidates or [None])[0]
    parts = (cand.content.parts if cand and cand.content else None) or []
    images = [p.inline_data for p in parts if p.inline_data and not p.thought]
    if images:
        return images[-1]

    finish = getattr(cand, "finish_reason", None)
    block = getattr(resp.prompt_feedback, "block_reason", None)
    reason = (getattr(block, "name", None) or getattr(finish, "name", None) or "NO_IMAGE")
    text = " ".join(p.text for p in parts if p.text and not p.thought).strip()
    detail = "; ".join(filter(None, [
        f"finish_reason={finish.name}" if finish else "",
        f"block_reason={block.name}" if block else "",
        f"model said: {text[:300]}" if text else "",
    ]))
    raise _NoImage(reason, detail)


def _est_usd(resp: types.GenerateContentResponse) -> float:
    """Cost of one call from its usage metadata, at Google list price."""
    from google.genai import types

    u = resp.usage_metadata
    if not u:
        return 0.0
    image_out = sum(
        d.token_count or 0 for d in (u.candidates_tokens_details or [])
        if d.modality == types.MediaModality.IMAGE
    )
    text_out = (u.candidates_token_count or 0) - image_out + (u.thoughts_token_count or 0)
    return (
        (u.prompt_token_count or 0) * _USD_PER_M_INPUT
        + text_out * _USD_PER_M_TEXT_OUT
        + image_out * _USD_PER_M_IMAGE_OUT
    ) / 1e6


async def _generate_one(
    client: genai.Client, contents: list[types.Part], config: types.GenerateContentConfig, host: str,
) -> tuple[types.Blob, float]:
    """One image. Content-filter misses are retried immediately (they're often
    flaky); a network outage is waited out and the request sent again, and so is
    a request that hangs past its timeout. Every answer is billed, a filtered one
    too: each is charged to the job as it comes."""
    from google.genai import errors

    spent = 0.0
    for attempt in range(_FILTER_RETRIES + 1):
        try:
            resp = await netwait.through_outages(
                lambda: client.aio.models.generate_content(model=_MODEL, contents=contents, config=config),
                host=host, tool="nano_banana",
            )
        except errors.APIError as exc:
            if exc.code in (401, 403):
                raise ToolError(
                    f"Google rejected the key ({exc.code}): check GEMINI_API_KEY / "
                    f"VERTEX_API_KEY. {exc.message}"
                )
            raise ToolError(f"Google API error {exc.code}: {exc.message}")
        usd = _est_usd(resp)
        spent += usd
        jobs.charge(usd)
        try:
            return _final_image(resp), spent
        except _NoImage as exc:
            if exc.reason in _FILTER_REASONS and attempt < _FILTER_RETRIES:
                log_progress("nano_banana", f"content filter ({exc.reason}), retrying…")
                continue
            raise _NoImageError(f"Nano Banana returned no image — {exc}", spent)
    raise AssertionError("unreachable")


_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def _estimate(args: dict) -> float:
    """Pre-call cost: tier price × images (+ refs). Without a resolution, the
    1K price — a canvas project may pick 2K, which the call itself prices."""
    tier = str(args.get("resolution") or "1K").upper()
    refs = len(args.get("image_urls") or [])
    return int(args.get("num_images") or 1) * (_USD_PER_IMAGE.get(tier, 0.113) + _USD_PER_REF * refs)


jobs.ESTIMATORS["nano_banana"] = _estimate


@tool(title="Nano Banana image", tags={"generate", "image"}, open_world=True, render=True)
async def nano_banana(
    prompt: str,
    image_urls: Optional[list[str]] = None,
    num_images: int = 1,
    resolution: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    enable_web_search: bool = False,
    seed: int = -1,
    thinking_level: str = "medium",
    region: Optional[str] = None,
    allow_over_cap: bool = False,
    ctx: Optional[Context] = None,
) -> dict:
    """Generate or edit an image with Nano Banana 3 (Google). Keyframes on a surface, surface masking, segmentation maps, character poses.

    No image_urls = text-to-image. With image_urls, each reference is labelled
    image_1, image_2, … in list order and the prompt addresses them by those
    names, e.g. "Place the character from image_2 on the wall in image_1".
    Load skill `image-prompting` before writing a prompt.

    Args:
        prompt: The image to make; name references as image_1, image_2, … (see above).
        image_urls: Reference images in label order, each a URL or local path: up to
            14, best ≤10 (quality drops with more).
        num_images: Images per call (1-4). For variations, prefer parallel calls with num_images=1 and slightly different prompts.
        resolution: "1K", "2K" or "4K" (billed per output token: ~$0.034 / $0.050 / $0.113 per image). Default: the project canvas's tier, else "1K".
        aspect_ratio: "auto", "21:9", "16:9", "3:2", "4:3", "5:4", "1:1", "4:5", "3:4", "2:3", "9:16", "4:1", "1:4", "8:1", "1:8". Default: "auto" with references (image_1's aspect: a canvas surface stays the canvas, a region's `shape` stays its box), else the project canvas's aspect, else "1:1". One image_1 already has is sent as "auto", so the surface stays aligned.
        enable_web_search: Use Google Search grounding for current events or real-world references.
        seed: Random seed (0-2147483647). It nudges the composition but does not reproduce an image exactly.
        thinking_level: How much the model reasons before drawing. "minimal" (~30% faster, fine for simple edits), "medium" (default), or "high".
        region: The region id or "group:<id>" this output is for: recorded with the render, so the app files it under that target.
        allow_over_cap: Only after Xander OKs it: run even though it takes the project past its spend cap.
    """
    image_urls = image_urls or []
    canvas = project.canvas()
    canvas_aspect, canvas_tier = project.canvas_aspect(canvas) if canvas else ("1:1", "1K")
    aspect_ratio = aspect_ratio or ("auto" if image_urls else canvas_aspect)
    resolution = resolution or canvas_tier
    if len(image_urls) > _MAX_REFS:
        raise ToolError(f"at most {_MAX_REFS} reference images (got {len(image_urls)}); best ≤10")
    if not 1 <= num_images <= 4:
        raise ToolError(f"num_images must be 1-4 (got {num_images})")
    resolution = resolution.upper()
    region_info = provenance.region_meta(region) if region else {}
    provenance.check_spend(
        _estimate({"num_images": num_images, "resolution": resolution, "image_urls": image_urls}),
        allow_over_cap,
    )
    client, backend = _client()
    from google.genai import types

    paths = list(await asyncio.gather(*(resolve_input_async(r) for r in image_urls)))
    sent_aspect = _sent_aspect(aspect_ratio, paths[0] if paths else None)
    image_config = types.ImageConfig(image_size=resolution)
    if sent_aspect != "auto":
        image_config.aspect_ratio = sent_aspect
    config = types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=image_config,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        seed=seed if seed >= 0 else None,
        tools=[types.Tool(google_search=types.GoogleSearch())] if enable_web_search else None,
        http_options=types.HttpOptions(timeout=_ATTEMPT_TIMEOUT_S.get(resolution, 240) * 1000),
    )
    contents = await _contents(prompt, paths)

    log_progress("nano_banana", f"Calling Google ({backend}, {_MODEL}) × {num_images}…")
    results = await with_keepalive(
        asyncio.gather(
            *(_generate_one(client, contents, config, _HOSTS[backend]) for _ in range(num_images)),
            return_exceptions=True,
        ),
        ctx, "Google",
    )
    ok = [r for r in results if not isinstance(r, BaseException)]
    failed = [r for r in results if isinstance(r, BaseException)]
    if not ok:
        raise failed[0]

    paths, costs = [], {}
    for blob, usd in ok:
        path = library.output_path("nano_banana", _EXT.get(blob.mime_type, ".png"))
        with open(path, "wb") as f:
            f.write(blob.data)
        paths.append(path)
        costs[str(Path(path).resolve())] = usd

    info = {
        "resolution": resolution, "aspect_ratio": sent_aspect,
        "mode": "edit" if image_urls else "txt2img",
        "num_images": len(paths), "backend": backend,
        "thinking_level": thinking_level,
        # what Google billed: the images delivered + the attempts of those that never came
        "est_usd": round(sum(usd for _, usd in ok) + sum(getattr(e, "spent", 0.0) for e in failed), 4),
    }
    if failed:
        info["failed"] = [str(e) for e in failed]
    return {
        "output_images": paths, "info": info,
        "_provenance": {"paid": True, "est_usd": costs,
                        "args": {"model": _MODEL, "backend": backend}, **region_info},
    }
