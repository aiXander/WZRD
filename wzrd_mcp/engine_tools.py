"""§5.10 authoring MCP — the engine slice of the WZRD RPC surface.

Exposes ONLY the authoring facets of the realtime engine to a local Claude
Code session: scoped reads (`get_scene_context`), facet-bound write verbs
(layers / effects / regions), and a design-preview frame. Live operator controls
(masters, promote/pull, preview source, probe thresholds) are deliberately
NOT tools — they are the human's UI knobs, and the human's `promote` is the
gate to the projector. Every write lands on the **design** leg (the engine's
blanket leg rule); no tool takes a `leg` parameter.

Transport: persistent JSON-RPC over WebSocket to the engine at
``ws://127.0.0.1:9123`` (override with ``WZRD_ENGINE_WS``). Localhost-only by
nature — these tools are disabled by default in ``server.py`` and enabled in
the local ``tools_config.json``; the Modal image never installs
``websockets``, so a cloud deployment cannot carry them.

Context economy: every read is self-contained (status header + recent
changes ride along), history is served as data (rev counter + change ring),
and the edit loop never re-emits whole scene JSON in either direction.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from collections import deque
from typing import Annotated, Any, Literal, Optional

from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from pydantic import Field

from . import project
from .compat import normalize_scene
from .server import tool

try:
    import websockets
except ImportError:  # pragma: no cover — the Modal image path
    websockets = None

_ENGINE_WS = os.environ.get("WZRD_ENGINE_WS", "ws://127.0.0.1:9123")

# Channels the persistent connection always listens on. Deliberately
# excludes `preview` (§2.6 demand gate: a standing preview subscription
# would keep the design leg rendering + JPEG-encoding all session) and the
# noisy `drivers`/`audio` channels (one-shot subscribed when the drivers
# facet is read).
_STANDING_CHANNELS = ["hot_reload", "connectivity", "fps", "deck", "masters", "changes"]

_FACETS = ("regions", "layers", "effects", "drivers")


def _engine_tool(title: str, **hints):
    """Register an engine tool via `server.tool()` — no-op passthrough when
    websockets is missing (cloud deployment), so importing this module never
    breaks the server."""

    def deco(fn):
        if websockets is None:
            return fn
        return tool(title=title, tags={"engine"}, **hints)(fn)

    return deco


# Structured args must be SAYABLE: a bare `dict` publishes an object schema
# with no properties, and a grammar-constrained decoder can then only emit {}.
_LAYER_SCHEMA = {
    "type": "object",
    "properties": {
        "select": {
            "type": "object",
            "description": 'Exactly one of {"region": …} | {"group": …} | {"all": true}; optional "merge": true with group/all: the regions become one surface (one clip, one shader frame across them; not with pick); optional "pick": {"mode": "random_each"|"random_static", "rate": {"driver": "clock.bars", "n": 4}}.',
        },
        "effect": {"type": "string", "description": "Effect name: built-in (tint, hueCycle, flash, wobble, videoClip) or from the shared effect library (author with upsert_effect)."},
        "params": {
            "type": "object",
            "description": 'Effect inputs of the layer\'s own effect: a constant ("#ffffff", 1.2) or a driver, e.g. {"driver": "audio.onset", "band": "low", "decay": 0.15}, {"driver": "clock.bars", "n": 4, "shape": "pingpong", "range": [0.2, 1.0]} (clock shapes: pingpong/sine = smooth, saw = default ramp+jump, ramp_down, square, random), {"driver": "ui.slider", "name": "x", "default": 0.1}, {"driver": "clip.energy", "target": "region_1", "feature": "level"|"warmth", "range": [0, 1]} (the brightness, or redness, of whatever clip that region or group:<id> plays, in sync with its playhead; 0 with nothing playing there). An `image`-type input takes a clip: {"clip": "/abs/library/x.mov", "placement": "region"|"bounds"|"canvas", "fit": "contain"|"fill"|"stretch"|"original", "rate": 1.0} (an absolute path — library clips — or one relative to the scene dir; HAP .mov or a .png/.jpg still). Defaults region + contain line a render up with the surface it was made for; bounds + fill makes any other footage cover the rectangle around the target. Also: "loop": "loop"|"bounce", "in"/"out" (trim, fractions), "restart": true, "zoom", "pan": [x, y], "flip_h", "flip_v".',
        },
    },
    "required": ["select", "effect"],
}
_LAYER_SCHEMA["properties"]["stages"] = {
    "type": "array",
    "description": "Optional chain feeding this layer's effect: each stage renders offscreen and its output is the next stage's `image`, ending in `effect` (which must declare an `image` input and is the only stage that lights the wall). Put a generator here to run it through a clip effect. A stage renders once over the layer's whole box, unmasked; pick/member lighting applies to `effect` only.",
    "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Stable and unique across the scene's layers and stages; dials and pins key on it."},
            "effect": {"type": "string", "description": "Effect name, as for the layer."},
            "params": {"type": "object", "description": "That effect's inputs, as for the layer."},
        },
        "required": ["id", "effect"],
    },
}
_DESCRIPTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "inputs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string", "description": "float | color | …"},
                    "default": {},
                    "min": {"type": "number"},
                    "max": {"type": "number"},
                    "step": {"type": "number"},
                    "unit": {"type": "string"},
                    "widget": {"type": "string"},
                    "integrate": {
                        "description": "float only: the engine also keeps the integral ∫ value · d(clock), read in "
                        "WGSL as i_param(i), so a phase built on a ridden speed dial never jumps. true (clock "
                        "seconds) or {\"clock\": \"seconds\" | \"bars\", \"wrap\": period}. Skill shader-craft.",
                    },
                },
                "required": ["name", "type"],
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Engine client — one persistent connection, background reader, sticky cache
# ---------------------------------------------------------------------------


class EngineClient:
    def __init__(self, uri: str) -> None:
        self.uri = uri
        self._conn = None
        self._reader: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        #: channel -> last payload (sticky channels replay on subscribe)
        self.sticky: dict[str, Any] = {}
        #: local mirror of the engine's change ring (push-fed)
        self.changes: deque = deque(maxlen=10)
        #: epoch/rev as last reported by hello / change events / replies
        self.epoch: Optional[int] = None
        self.rev: Optional[int] = None
        #: time.time() of the first failed connect since last success
        self.down_since: Optional[float] = None
        self._frame_waiters: dict[str, list[asyncio.Future]] = {}

    # -- connection -------------------------------------------------------

    async def ensure_connected(self) -> None:
        if self._conn is not None:
            return
        async with self._lock:
            if self._conn is not None:
                return
            try:
                conn = await websockets.connect(
                    self.uri, open_timeout=3, max_size=32 * 1024 * 1024
                )
            except Exception as exc:
                if self.down_since is None:
                    self.down_since = time.time()
                since = time.strftime("%H:%M:%S", time.localtime(self.down_since))
                raise ToolError(
                    f"engine unreachable since {since} at {self.uri} — start the WZRD "
                    "engine first (wzrd-app Tauri shell, or headless: "
                    "`render-core --scene <scene.json> --ws-addr 127.0.0.1:9123`). "
                    f"({exc})"
                )
            self._conn = conn
            self.down_since = None
            self._reader = asyncio.create_task(self._read_loop(conn))
            # Declare actor identity once per session (never per call), then
            # attach the standing telemetry subscription.
            hello = await self._request("hello", {"actor": "agent"})
            self.epoch = hello.get("epoch")
            self.rev = hello.get("rev")
            await self._request("telemetry.subscribe", {"channels": _STANDING_CHANNELS})

    async def _read_loop(self, conn) -> None:
        try:
            async for raw in conn:
                try:
                    msg = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if msg.get("method") == "telemetry.event":
                    params = msg.get("params") or {}
                    ch = params.get("channel")
                    payload = params.get("payload")
                    if not ch:
                        continue
                    self.sticky[ch] = payload
                    if ch == "changes" and isinstance(payload, dict):
                        rev = payload.get("rev")
                        if not self.changes or self.changes[-1].get("rev") != rev:
                            self.changes.append(payload)
                        if isinstance(rev, int):
                            self.rev = max(self.rev or 0, rev)
                        if payload.get("epoch") is not None:
                            self.epoch = payload["epoch"]
                    for fut in self._frame_waiters.pop(ch, []):
                        if not fut.done():
                            fut.set_result(payload)
                elif msg.get("id") in self._pending:
                    fut = self._pending.pop(msg["id"])
                    if not fut.done():
                        fut.set_result(msg)
        except Exception:
            pass
        finally:
            self._conn = None
            if self.down_since is None:
                self.down_since = time.time()
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("engine connection dropped"))
            self._pending.clear()
            for waiters in self._frame_waiters.values():
                for fut in waiters:
                    if not fut.done():
                        fut.set_exception(ConnectionError("engine connection dropped"))
            self._frame_waiters.clear()

    # -- request/response -------------------------------------------------

    async def _request(self, method: str, params: dict | None, timeout: float = 10.0):
        conn = self._conn
        if conn is None:
            raise ToolError("engine connection dropped mid-call — retry the tool")
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await conn.send(
            json.dumps(
                {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
            )
        )
        try:
            msg = await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self._pending.pop(rid, None)
            raise ToolError(
                f"{method} timed out after {timeout:.0f}s (transport safety net — the "
                f"probe itself takes ~1-2s). Last known status:\n{self.status_header()}"
            )
        except ConnectionError as exc:
            raise ToolError(f"{method}: {exc}")
        if "error" in msg:
            raise ToolError(f"{method}: {msg['error'].get('message', msg['error'])}")
        result = msg.get("result")
        if isinstance(result, dict):
            if isinstance(result.get("rev"), int):
                self.rev = result["rev"]
            if result.get("epoch") is not None:
                self.epoch = result["epoch"]
        return result

    async def request(self, method: str, params: dict | None = None, timeout: float = 10.0):
        await self.ensure_connected()
        return await self._request(method, params, timeout)

    async def wait_frame(self, channel: str, timeout: float = 6.0):
        """One frame off a telemetry channel (used with a temporary
        subscription — preview / drivers / audio)."""
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._frame_waiters.setdefault(channel, []).append(fut)
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            raise ToolError(f"no `{channel}` frame arrived within {timeout:.0f}s")

    # -- status header ----------------------------------------------------

    def status_header(self) -> str:
        """The tiny self-contained header riding every read — makes any
        earlier tool output safe to compact away."""
        if self._conn is None:
            since = (
                time.strftime("%H:%M:%S", time.localtime(self.down_since))
                if self.down_since
                else "boot"
            )
            return (
                f"engine: UNREACHABLE since {since} ({self.uri}) — start the WZRD "
                "engine (Tauri shell or `render-core --ws-addr 127.0.0.1:9123`)"
            )
        parts = [f"engine: connected {self.uri} | epoch {self.epoch} rev {self.rev}"]
        fps = self.sticky.get("fps") or {}
        deck = self.sticky.get("deck") or {}
        if fps:
            mode = "presenting" if fps.get("presenting", True) else "offscreen"
            parts.append(f"fps {fps.get('fps', 0):.0f} ({mode})")
        if deck:
            parts.append(
                f"deck: promote={deck.get('promote')} preview={deck.get('preview_source')}"
            )
        hot = self.sticky.get("hot_reload") or {}
        if hot:
            probe = hot.get("probe") or {}
            verdict = (
                f" probe={probe.get('band')} {probe.get('predicted_p95_ms', 0):.1f}ms"
                if probe
                else ""
            )
            ok = "ok" if hot.get("ok") else f"FAIL ({hot.get('message')})"
            parts.append(f"last apply [{hot.get('target')}]: {ok}{verdict}")
        masters = self.sticky.get("masters") or {}
        d = masters.get("design") or {}
        if d:
            parts.append(
                "design masters: "
                f"bri {d.get('brightness', 1):.2f} spd {d.get('speed', 1):.2f} "
                f"sat {d.get('saturation', 1):.2f} audio {d.get('audioListen', 1):.2f}"
            )
        return " | ".join(parts)

    def recent_changes_text(self, entries=None) -> str:
        entries = entries if entries is not None else list(self.changes)
        if not entries:
            return "recent changes: (none this session)"
        lines = ["recent changes (rev · actor · facet · summary):"]
        for e in entries[-10:]:
            ts = time.strftime("%H:%M:%S", time.localtime((e.get("ts_ms") or 0) / 1000))
            lines.append(
                f"  r{e.get('rev')} {ts} {e.get('actor')} {e.get('facet')}: {e.get('summary')}"
            )
        return "\n".join(lines)


_client = EngineClient(_ENGINE_WS)


# ---------------------------------------------------------------------------
# Rendering helpers (digest = terse aligned lines, not pretty JSON)
# ---------------------------------------------------------------------------


def _fmt_param(value: Any) -> str:
    if isinstance(value, dict) and "clip" in value:
        # C5 image param: {clip, placement?, rate?}
        rate = value.get("rate", 1)
        extra = f", rate={rate:g}" if isinstance(rate, (int, float)) and rate != 1 else ""
        if value.get("fit") not in (None, "contain"):
            extra += f", fit={value['fit']}"
        return f"clip({value['clip']}, {value.get('placement', 'region')}{extra})"
    if isinstance(value, dict) and "driver" in value:
        extras = ",".join(f"{k}={v}" for k, v in value.items() if k != "driver")
        return f"{value['driver']}({extras})" if extras else str(value["driver"])
    if isinstance(value, list):
        return "[" + ",".join(f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in value) + "]"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _resolve_selector(select: dict, pack: dict) -> list[str]:
    regions = pack.get("regions", [])
    if select.get("all") or select.get("canvas"):  # canvas: the whole frame, so every region and more
        return [r["id"] for r in regions]
    if select.get("region"):
        return [select["region"]] if any(r["id"] == select["region"] for r in regions) else []
    group = select.get("group")
    if group:
        for g in pack.get("groups", []):
            if g["id"] == group:
                return list(g["members"])
    return []  # `merge` targets the same regions; only how they're drawn differs


def _region_groups(pack: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for g in pack.get("groups", []):
        for m in g.get("members", []):
            out.setdefault(m, []).append(g["id"])
    return out


def _render_regions(pack: dict, depth: str, ids: Optional[list[str]]) -> str:
    groups_of = _region_groups(pack)
    lines = [
        f"regions ({len(pack.get('regions', []))} @ {pack.get('width')}x{pack.get('height')}, "
        f"pack {pack.get('pack_dir')}):"
    ]
    for r in pack.get("regions", []):
        if ids and r["id"] not in ids and (r.get("label") or "") not in ids:
            continue
        c = r.get("centroid")
        centroid = f"({c[0]:.0f},{c[1]:.0f})" if c else "?"
        label = f" label={r['label']!r}" if r.get("label") else ""
        grps = ",".join(groups_of.get(r["id"], [])) or "-"
        line = (
            f"  {r['id']}{label} groups=[{grps}] z={r.get('z', 0)} centroid={centroid}"
        )
        if depth == "full":
            line += f" bbox={r.get('bbox')}"
            if r.get("source_box"):
                line += f" source_box={r['source_box']}"
            line += f" mask={r.get('mask_path')}"
        lines.append(line)
    if len(lines) == 1:
        lines.append("  (no regions matched)")
    for g in pack.get("groups", []) if not ids else []:
        box = f" source_box={g.get('source_box')}" if depth == "full" else ""
        lines.append(f"  group {g['id']}: {','.join(g.get('members', []))}{box}")
    return "\n".join(lines)


def _render_layers(
    scene: dict, pack: dict, overrides: dict, depth: str, ids: Optional[list[str]]
) -> str:
    layers = normalize_scene(scene).get("layers", [])
    bpm = (scene.get("transport") or {}).get("bpm", 120)
    lines = [
        f"scene: transport.bpm={bpm} | layers={len(layers)} | post={len(scene.get('post', []))}"
    ]
    for layer in layers:
        if ids and layer.get("id") not in ids:
            continue
        if depth == "full":
            lines.append(f"  {layer.get('id')}: {json.dumps(layer, indent=2)}")
            continue
        select = layer.get("select") or {}
        sel_desc = ",".join(f"{k}={v}" for k, v in select.items() if k != "pick")
        if select.get("pick"):
            sel_desc += f" pick={select['pick'].get('mode')}"
        resolved = _resolve_selector(select, pack)
        shown = ",".join(resolved[:6]) + ("…" if len(resolved) > 6 else "")
        effect = layer.get("effect")
        effect_name = effect if isinstance(effect, str) else "(inline wgsl)"
        for stage in reversed(layer.get("stages") or []):
            stage_effect = stage.get("effect")
            stage_name = stage_effect if isinstance(stage_effect, str) else "(inline wgsl)"
            stage_params = ", ".join(f"{k}={_fmt_param(v)}" for k, v in (stage.get("params") or {}).items())
            effect_name = f"{stage.get('id')}:{stage_name}({stage_params}) → {effect_name}"
        params = layer.get("params") or {}
        pdesc = ", ".join(f"{k}={_fmt_param(v)}" for k, v in params.items())
        ov = overrides.get(layer.get("id"), {})
        ovdesc = (
            " [overridden: " + ", ".join(f"{k}={v:g}" for k, v in ov.items()) + "]"
            if ov
            else ""
        )
        lines.append(
            f"  {layer.get('id')}: {sel_desc} → [{shown or 'NO MATCH'}] → "
            f"{effect_name}({pdesc}){ovdesc}"
        )
    if len(layers) == 0:
        lines.append("  (no layers — scene is empty; use upsert_layer)")
    return "\n".join(lines)


def _show_clips(scene_dir: str) -> list[tuple[str, Optional[str], float]]:
    """(clip path, region, mtime) of every playable clip made for this show:
    library renders recorded with `project` = the scene folder's name
    (absolute paths), plus legacy clips in `<scene>/generated/` with C2
    sidecars (relative paths). Read from this machine's disk + library.db."""
    out: dict[str, tuple[str, Optional[str], float]] = {}
    try:
        from . import library

        rows = library.query(
            "SELECT f.path, f.mtime, r.region FROM files f JOIN renders r ON r.id = f.render_id "
            "WHERE r.project = ? AND f.codec IN ('hap', 'dxv') AND f.missing = 0", (os.path.basename(scene_dir),))
        for r in rows:
            if os.path.isfile(r["path"]):
                out[r["path"]] = (r["path"], r["region"], r["mtime"])
    except Exception:  # noqa: BLE001 — no library is not an error here
        pass
    gen = os.path.join(scene_dir, "generated")
    if os.path.isdir(gen):
        for f in os.listdir(gen):
            full = os.path.join(gen, f)
            if not f.lower().endswith(".mov") or full in out:
                continue
            region = None
            try:
                with open(full + ".meta.json") as fh:
                    region = json.load(fh).get("region")
            except (OSError, ValueError):
                pass
            out[full] = (f"generated/{f}", region, os.path.getmtime(full))
    return sorted(out.values(), key=lambda c: c[2], reverse=True)


def _render_clips(scene_dir: Optional[str], depth: str) -> str:
    """The show's playable clips, newest first, as the paths an `image.clip`
    param takes (absolute for library clips, scene-relative for legacy ones)."""
    if not scene_dir:
        return "clips: none (no scene dir)"
    clips = _show_clips(scene_dir)
    if not clips:
        return ("clips: none made for this show yet (render with playable=true, or "
                "make_playable an existing video)")
    limit = None if depth == "full" else 12
    lines = [f"clips ({len(clips)} made for this show, newest first; use the path as image.clip):"]
    for path, region, _ in clips[:limit]:
        target = region if str(region).startswith("group:") else f"region {region}"
        lines.append(f"  {path}" + (f"  (made for {target})" if region else ""))
    if limit and len(clips) > limit:
        lines.append(f"  … {len(clips) - limit} older (depth='full' lists all)")
    return "\n".join(lines)


def _is_generator(inputs: list[dict]) -> bool:
    """No clip-needing `image` input: it makes its own picture. The app's `needsClip` rule."""
    return not any(i.get("type") == "image" and i.get("default") is None for i in inputs)


def _effect_labels() -> dict[str, str]:
    """Shader id → the display name the operator gave it, from the library's
    `library.json` (the app is its only writer; a missing file just means no names)."""
    root = os.environ.get("WZRD_EFFECTS_ROOT") or os.path.expanduser("~/WZRD/effects")
    try:
        with open(os.path.join(root, "library.json")) as f:
            labels = json.load(f).get("labels")
    except (OSError, ValueError, AttributeError):
        return {}
    return labels if isinstance(labels, dict) else {}


def _labelled(name: Any, labels: dict[str, str]) -> str:
    return f'{name} "{labels[name]}"' if name in labels else str(name)


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _name_clash(name: str, catalog: list[dict], labels: dict[str, str]) -> Optional[str]:
    """The shader a NEW id would collide with: its id, or a display name it would read
    the same as. Ignores case and punctuation: the disk is case-insensitive, so `Fire`
    and `fire` are one folder, and `burning_flame` would read as "Burning flame"."""
    key = _name_key(name)
    for e in catalog:
        other = e.get("name", "")
        if key in (_name_key(other), _name_key(labels.get(other, ""))):
            return other
    return None


def _render_effect_digest(catalog: list[dict]) -> str:
    labels = _effect_labels()
    lines = [f"effects ({len(catalog)}; id, then the operator's name for it if they gave one):"]
    for e in sorted(catalog, key=lambda x: x.get("name", "")):
        inputs = ", ".join(i.get("name", "?") for i in e.get("inputs", []))
        role = "generator" if _is_generator(e.get("inputs", [])) else "effect"
        lines.append(f"  {_labelled(e.get('name'), labels)} ({e.get('kind')} {role}): {inputs or 'no inputs'}")
    return "\n".join(lines)


def _render_effect_full(desc: dict) -> str:
    lines = [f"effect {_labelled(desc.get('name'), _effect_labels())} ({desc.get('kind')}):"]
    for i in desc.get("inputs", []):
        meta = " ".join(
            f"{k}={i[k]}" for k in ("min", "max", "step", "unit", "widget", "integrate") if i.get(k) is not None
        )
        lines.append(
            f"  {i.get('name')}: {i.get('type')} default={_fmt_param(i.get('default'))} {meta}".rstrip()
        )
    if desc.get("wgsl"):
        lines.append("  --- shader.wgsl ---")
        lines.append(desc["wgsl"].rstrip())
    return "\n".join(lines)


def _image_block(b64: str):
    """Best-effort MCP image content block from base64 JPEG."""
    try:
        return Image(data=base64.b64decode(b64), format="jpeg")
    except Exception:
        return None


def _apply_reply_text(result: dict, what: str) -> str:
    rev = result.get("rev")
    probe = result.get("probe") or {}
    if probe:
        verdict = (
            f"probe: {probe.get('band')} (predicted full-res p95 "
            f"{probe.get('predicted_p95_ms', 0):.1f} ms)"
        )
    else:
        verdict = "probe: not run (no new pipelines — cached shaders reused)"
    text = f"r{rev}: {what} applied to the design leg. {verdict}"
    # C5 — a clip that fails to open (missing file, unsupported codec, no BC on this
    # GPU) doesn't fail the apply: that layer draws nothing.
    for w in result.get("warnings") or []:
        text += f"\nWARNING: {w}"
    return text


def _apply_reply(result: dict, what: str) -> list:
    out: list = [_apply_reply_text(result, what)]
    thumb = (result.get("probe") or {}).get("thumbnail_b64")
    if thumb:
        img = _image_block(thumb)
        if img is not None:
            out.append(img)
    return out


# ---------------------------------------------------------------------------
# The film verdict of a memory effect (shader-memory K14)
# ---------------------------------------------------------------------------

_FILM_AT = (1, 3, 10)        # seconds simulated; the frames the reply carries
_FILM_SCALE = 0.5
_FILM_TIMEOUT = 75.0         # inside upsert_effect's tools_config timeout
# Operator faders the film ignores: a muted layer runs no update (K10), and the film
# is about what the effect does, not where the operator left the fader.
_FILM_DROP = ("@mute", "@solo", "@opacity")

_MEMORY_GLOSS = {
    "steady": "the memory levels off by 10 s: trails hold without filling the wall",
    "grows": "the memory's mean is still rising at 10 s: decay too close to 1, or update adds light (+) "
             "faster than it fades; take the max with new light instead",
    "dies": "the memory is all zero by 10 s: update writes nothing that lasts (a threshold nothing passes, an "
            "empty image, or decay near 0)",
    "blew up": "the sanitizer fired: the memory hit its ±65 000 clamp (a gain above 1 in update, decay "
               "past 1) or update wrote NaN/Inf (a division by zero, sqrt/log/pow of a negative, normalize "
               "of a zero vector)",
}


def _layer_uses(layer: dict, name: str) -> bool:
    def is_it(ref: Any) -> bool:
        return ref == name or (isinstance(ref, dict) and ref.get("name") == name)
    return is_it(layer.get("effect")) or any(is_it(s.get("effect")) for s in layer.get("stages") or [])


def _absolute_clips(params: Any, scene_dir: str) -> Any:
    """A layer's params with every `{"clip": …}` path made absolute against the show."""
    if not isinstance(params, dict):
        return params
    out = {}
    for key, value in params.items():
        if isinstance(value, dict) and isinstance(value.get("clip"), str) and not os.path.isabs(value["clip"]):
            value = {**value, "clip": os.path.join(scene_dir, value["clip"])}
        out[key] = value
    return out


def _film_scene(scene: dict, layer: dict, scene_dir: str) -> dict:
    """The one-layer scene `--still` renders from a temp dir: the layer (target, dials,
    stages), the show's pack made absolute, the transport bpm."""
    params = {k: v for k, v in _absolute_clips(layer.get("params") or {}, scene_dir).items() if k not in _FILM_DROP}
    one = {**layer, "params": params}
    if layer.get("stages"):
        one["stages"] = [{**s, "params": _absolute_clips(s.get("params") or {}, scene_dir)} for s in layer["stages"]]
    pack = scene.get("pack", "")
    return {"version": scene.get("version", 1), "pack": os.path.join(scene_dir, pack),
            "transport": {"bpm": (scene.get("transport") or {}).get("bpm", 120)}, "post": [], "layers": [one]}


def _stage_show_files(scene_dir: str, work: str) -> None:
    """The show's conditioning maps (their index's pack made absolute, as bench.rs does)
    and its wall calibration, so the film's surface reads match the show's."""
    cond = os.path.join(scene_dir, "conditioning")
    index = os.path.join(cond, "maps.json")
    if os.path.isfile(index):
        os.makedirs(os.path.join(work, "conditioning"))
        for entry in os.listdir(cond):
            if entry != "maps.json":
                os.symlink(os.path.join(cond, entry), os.path.join(work, "conditioning", entry))
        with open(index) as f:
            idx = json.load(f)
        if isinstance(idx.get("pack"), str):
            idx["pack"] = os.path.realpath(os.path.join(scene_dir, idx["pack"]))
        with open(os.path.join(work, "conditioning", "maps.json"), "w") as f:
            json.dump(idx, f)
    cal = os.path.join(scene_dir, "wall_model.json")
    if os.path.isfile(cal):
        os.symlink(cal, os.path.join(work, "wall_model.json"))


def _effects_dir(scene_dir: str, name: str, wgsl: str) -> str:
    """The folder the engine just wrote the shader into: the app's library, or a
    headless engine's `<scene_dir>/effects`."""
    library = os.environ.get("WZRD_EFFECTS_ROOT") or os.path.expanduser("~/WZRD/effects")
    found = []
    for root in (library, os.path.join(scene_dir, "effects")):
        try:
            with open(os.path.join(root, name, "shader.wgsl")) as f:
                if f.read() == wgsl:
                    return root
            found.append(root)
        except OSError:
            pass
    return found[0] if found else library


def _crop_jpeg(path: str, box: Optional[list]) -> Optional[bytes]:
    """A still cropped to the memory's uv box, re-encoded."""
    from io import BytesIO

    from PIL import Image as PILImage

    try:
        im = PILImage.open(path).convert("RGB")
    except OSError:
        return None
    if box and len(box) == 4:
        w, h = im.size
        x0, x1 = sorted((min(max(box[0], 0.0), 1.0) * w, min(max(box[2], 0.0), 1.0) * w))
        y0, y1 = sorted((min(max(box[1], 0.0), 1.0) * h, min(max(box[3], 0.0), 1.0) * h))
        x0, y0 = int(x0), int(y0)
        im = im.crop((x0, y0, max(int(round(x1)), x0 + 1), max(int(round(y1)), y0 + 1)))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _memory_line(stats: dict) -> str:
    """`memory: <diagnosis> — gloss (the mean's path, the peak)`."""
    diagnosis = stats.get("diagnosis")
    if not diagnosis:
        return "memory: no diagnosis came back (still.json has no memory_stats for this layer)"
    text = f"memory: {diagnosis} — {_MEMORY_GLOSS.get(diagnosis, 'unknown diagnosis')}"
    samples = [s for s in stats.get("samples") or [] if isinstance(s, dict)]
    if samples:
        def at(t: float) -> dict:
            return min(samples, key=lambda s: abs(s.get("t", 0) - t))
        means = " → ".join(f"{max((at(t).get('mean') or [0])[:3]):.2f}" for t in _FILM_AT)
        peak = max(max((s.get("max") or [0])[:3]) for s in samples)
        text += f" (rgb mean {means} at {'/'.join(map(str, _FILM_AT))} s, peak {peak:.2f})"
    return text


def _film_reply(report: dict, layer: dict) -> list:
    """The film's line + frames from `still.json`: the memory's stats for the layer (or
    the stage holding the memory), each still cropped to the memory's box."""
    stats_all = report.get("memory_stats") or {}
    keys = [layer.get("id")] + [s.get("id") for s in layer.get("stages") or []]
    stats = next((stats_all[k] for k in keys if k in stats_all), None)
    if stats is None and len(stats_all) == 1:
        stats = next(iter(stats_all.values()))
    stats = stats or {}
    frames = [s for s in report.get("stills") or [] if s.get("path")]
    moments = ", ".join("%g s" % s.get("at", 0) for s in frames)
    text = (f"film: layer '{layer.get('id')}' simulated {_FILM_AT[-1]} s offscreen "
            f"({report.get('warmup_frames', 0)} frames, ½ res, audio at peak); frames at {moments}, "
            f"cropped to its memory box.\n{_memory_line(stats)}")
    for w in report.get("warnings") or []:
        text += f"\nfilm warning: {w}"
    out: list = [text]
    for s in frames:
        data = _crop_jpeg(s["path"], stats.get("box"))
        if data:
            out.append(Image(data=data, format="jpeg"))
    return out


async def _memory_film(name: str, wgsl: str) -> list:
    """K14: render the first design layer using a memory effect for 10 s with
    `render-core --still`, and return the reply's film line + frames. Never raises: the
    shader is written whatever the film does."""
    import shutil
    import tempfile

    state = await _client.request("scene.getState", {"leg": "design"})
    scene = normalize_scene(json.loads(state["json"]))
    scene_dir = state.get("scene_dir") or ""
    layer = next((lay for lay in scene.get("layers") or [] if _layer_uses(lay, name)), None)
    if layer is None:
        return [f"film: not run — no design layer uses '{name}' yet. Add one (upsert_layer) to get the "
                "memory's film and diagnosis on the next upsert."]
    from wzrd.wall_model import engine_binary

    binary = engine_binary()
    if not binary.is_file():
        return [f"film: not run — no engine binary at {binary} (cargo build --release in render-core/, "
                "or set WZRD_RENDER_CORE)."]
    work = tempfile.mkdtemp(prefix="wzrd_film_")
    try:
        _stage_show_files(scene_dir, work)
        scene_path = os.path.join(work, "scene.json")
        with open(scene_path, "w") as f:
            json.dump(_film_scene(scene, layer, scene_dir), f)
        out_dir = os.path.join(work, "out")
        command = [str(binary), "--still", "--scene", scene_path, "--effects", _effects_dir(scene_dir, name, wgsl),
                   "--at", ",".join(map(str, _FILM_AT)), "--out", out_dir, "--scale", str(_FILM_SCALE)]
        if shutil.which("nice"):  # it may run beside a projector; K11's pacing guards the GPU
            command = ["nice", "-n", "10", *command]
        proc = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "RUST_LOG": "error"})
        try:
            _, err = await asyncio.wait_for(proc.communicate(), _FILM_TIMEOUT)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return [f"film: render-core --still timed out after {_FILM_TIMEOUT:.0f} s; no diagnosis."]
        try:
            with open(os.path.join(out_dir, "still.json")) as f:
                report = json.load(f)
        except (OSError, ValueError):
            report = {}
        if proc.returncode != 0 or not report.get("ok", False):
            errors = report.get("errors") or []
            why = "; ".join(e.get("message", "") for e in errors[:2]) or err.decode(errors="replace").strip()[-400:]
            return [f"film: render-core --still failed (exit {proc.returncode}): {why or 'no message'}"]
        return _film_reply(report, layer)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# The read tool
# ---------------------------------------------------------------------------


def _show_status(scene_dir: Optional[str]) -> str:
    """The status line naming the show (region and asset tools read it), and a warning when the
    engine plays something else: a standalone `render-core` on :9123, or a scene dir that isn't
    a show. Engine tools act on what the engine plays. A warning only: writes still go through."""
    show = project.active_show()
    if not show:
        return f"show: none open ({project.NO_SHOW}); the engine plays {scene_dir}"
    line = f'show: "{show}"'
    if scene_dir and os.path.realpath(scene_dir) != os.path.realpath(project.project_dir(show)):
        line += (f'\nWARNING: the engine plays {scene_dir}, not "{show}". Engine tools act on what it '
                 f'plays, the other tools on "{show}". Tell the operator before going on.')
    return line


@_engine_tool("Read engine scene", read_only=True)
async def get_scene_context(
    scope: Optional[list[Literal["regions", "layers", "effects", "drivers"]]] = None,
    depth: Literal["digest", "full"] = "digest",
    ids: Optional[list[str]] = None,
    since_rev: Optional[int] = None,
) -> str:
    """Read the current engine/scene state. CALL THIS FIRST on every operator
    command — it reflects the human's UI edits the instant they hit the
    engine (reads engine memory, never disk).

    Omit everything for the orient call: a full-breadth digest (every
    region with its human labels + groups, every layer one-liner with
    resolved selector targets, effect names, live driver values) plus a
    status header and recent changes — a few hundred tokens. Then scope
    further reads to the facets the task touches.

    depth="full" REQUIRES an explicit scope (breadth is cheap, depth must be
    aimed). Use ids to drill down: scope=["effects"], depth="full",
    ids=["bloom"] returns one descriptor + its WGSL and nothing else.

    since_rev: elide facet sections with no changes after that rev (use the
    rev a previous call returned). On engine restart or ring wrap you get a
    full digest with an explicit note — never a silently-partial diff.
    """
    scopes = list(scope) if scope else list(_FACETS)
    for s in scopes:
        if s not in _FACETS:
            raise ToolError(f"unknown facet {s!r}; valid: {', '.join(_FACETS)}")
    if depth == "full" and not scope:
        raise ToolError(
            "depth='full' requires an explicit scope — full-everything is too big. "
            "Pick facets, e.g. scope=['effects'], and narrow with ids=[…]."
        )

    await _client.ensure_connected()
    state = await _client.request("scene.getState", {})

    # Change ring (authoritative backfill; also drives since_rev elision).
    ring = await _client.request(
        "changes.list",
        {"since_rev": since_rev, "epoch": _client.epoch if since_rev is not None else None},
    )
    entries = ring.get("entries", [])
    note = ring.get("note")
    _client.rev = ring.get("rev", _client.rev)
    header = f"{_client.status_header()}\n{_show_status(state.get('scene_dir'))}"

    if since_rev is not None and not note:
        touched = {e.get("facet") for e in entries}
        # regions changes also invalidate layer target resolution.
        if "regions" in touched:
            touched.add("layers")
        scopes = [s for s in scopes if s in touched]
        if not scopes:
            return "\n".join(
                [
                    header,
                    f"no changes since rev {since_rev} — your view is current.",
                ]
            )

    sections: list[str] = [header]
    if note:
        sections.append(f"NOTE: {note}")
    sections.append(_client.recent_changes_text(entries if entries else None))

    pack = None
    if "regions" in scopes or "layers" in scopes:
        pack = await _client.request("pack.info")

    if "regions" in scopes:
        sections.append(_render_regions(pack, depth, ids))

    if "layers" in scopes:
        try:
            scene = json.loads(state["json"])
        except (KeyError, ValueError) as exc:
            raise ToolError(f"scene state unreadable: {exc}")
        params = await _client.request("param.list", {})
        sections.append(
            _render_layers(scene, pack, params.get("overrides", {}), depth, ids)
        )
        sections.append(_render_clips(state.get("scene_dir"), depth))

    if "effects" in scopes:
        if depth == "full":
            names = ids
            if not names:
                catalog = (await _client.request("effect.describe", {})).get("effects", [])
                names = [e["name"] for e in catalog]
            for n in names:
                desc = await _client.request("effect.describe", {"name": n})
                sections.append(_render_effect_full(desc))
        else:
            catalog = (await _client.request("effect.describe", {})).get("effects", [])
            if ids:
                catalog = [e for e in catalog if e.get("name") in ids]
            sections.append(_render_effect_digest(catalog))

    if "drivers" in scopes:
        # One-shot subscription — drivers/audio are 10-30 Hz channels; a
        # standing subscription would spam this client for nothing.
        await _client.request(
            "telemetry.subscribe", {"channels": _STANDING_CHANNELS + ["drivers", "audio"]}
        )
        try:
            rows = await _client.wait_frame("drivers", timeout=3.0)
            audio = None
            if depth == "full":
                audio = await _client.wait_frame("audio", timeout=3.0)
        finally:
            await _client.request(
                "telemetry.subscribe", {"channels": _STANDING_CHANNELS}
            )
        lines = ["drivers (design leg, live values):"]
        for r in (rows or {}).get("drivers", []):
            ov = " [override]" if r.get("overridden") else ""
            lines.append(
                f"  {r.get('layer_id')}.{r.get('param_name')} = "
                f"{r.get('value', 0):.3f} ({r.get('source')}){ov}"
            )
        if len(lines) == 1:
            lines.append("  (no driver-bound params in the design scene)")
        if depth == "full" and audio:
            lines.append(
                f"  audio bands L/M/H: {audio.get('band_low', 0):.2f}/"
                f"{audio.get('band_mid', 0):.2f}/{audio.get('band_high', 0):.2f} | "
                f"onsets: {audio.get('onset_low', 0):.2f}/{audio.get('onset_mid', 0):.2f}/"
                f"{audio.get('onset_high', 0):.2f}"
            )
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Write verbs — each binds to exactly one facet
# ---------------------------------------------------------------------------


@_engine_tool("Upsert layer", idempotent=True)
async def upsert_layer(
    id: str,
    layer: Annotated[dict[str, Any], Field(json_schema_extra=_LAYER_SCHEMA)],
) -> list:
    """Create or replace ONE layer in the design scene (facet: layers).
    The rest of the scene never enters context: this does an engine-side
    read → splice → compare-and-swap write, and rejects with a re-read
    instruction if the design moved since (retry by calling again).

    `layer` is the full layer object: {"select": {...}, "effect": "name",
    "params": {...}} — the `id` field is set from the id argument. Check the
    probe verdict in the reply before reporting success; a thumbnail of the
    design composite rides along when shaders were rebuilt.

    Playing a clip on a region (gig plan C5): effect "videoClip" (or any
    effect declaring an `image` input) with
    params {"image": {"clip": "generated/tf_0412.mov", "placement": "region",
    "rate": 1.0}, "gain": 1.0}. `clip` is an absolute path (library
    clips) or relative to the scene dir — take it from the clips list
    get_scene_context prints. "region" (default) fits the
    clip into each target region's source_box ("contain", never stretched);
    "canvas" plays it full-frame cut by the mask. The playhead is the leg's
    clock × rate, looping. A clip that can't load comes back as a WARNING —
    that layer draws nothing; fix the path rather than reporting success.

    A generator through a clip effect: add "stages": [{"id": "src", "effect":
    "<generator>", "params": {...}}]; the layer's effect then reads it as its
    image instead of a clip. Works on design only; going live stays the operator's TAKE.
    """
    state = await _client.request("scene.getState", {})
    try:
        scene = normalize_scene(json.loads(state["json"]))
    except (KeyError, ValueError) as exc:
        raise ToolError(f"scene state unreadable: {exc}")
    base_rev = state.get("rev")
    new = dict(layer)
    new["id"] = id
    layers = scene.setdefault("layers", [])
    replaced = False
    for i, existing in enumerate(layers):
        if existing.get("id") == id:
            layers[i] = new
            replaced = True
            break
    if not replaced:
        layers.append(new)
    result = await _client.request(
        "scene.load",
        {"json": json.dumps(scene, indent=2), "base_rev": base_rev},
        timeout=15.0,
    )
    verb = "replaced" if replaced else "added"
    return _apply_reply(result, f"layer '{id}' {verb}")


@_engine_tool("Remove layer", destructive=True, idempotent=True)
async def remove_layer(id: str) -> list:
    """Remove one layer from the design scene by id (facet: layers)."""
    state = await _client.request("scene.getState", {})
    scene = normalize_scene(json.loads(state["json"]))
    base_rev = state.get("rev")
    layers = scene.get("layers", [])
    kept = [layer for layer in layers if layer.get("id") != id]
    if len(kept) == len(layers):
        available = [layer.get("id") for layer in layers]
        raise ToolError(f"no layer with id {id!r}; layers: {available}")
    scene["layers"] = kept
    result = await _client.request(
        "scene.load",
        {"json": json.dumps(scene, indent=2), "base_rev": base_rev},
        timeout=15.0,
    )
    return _apply_reply(result, f"layer '{id}' removed")


@_engine_tool("Upsert WGSL effect", idempotent=True)
async def upsert_effect(
    name: str,
    wgsl: str,
    descriptor: Annotated[Optional[dict[str, Any]], Field(json_schema_extra=_DESCRIPTOR_SCHEMA)] = None,
    update: Annotated[bool, Field(description="True to change the existing shader with this id. False creates a new one and refuses an id that's taken.")] = False,
) -> list:
    """Write or update a shader in the library every show shares (facet: effects).

    Decide its role first; the descriptor decides where the operator finds it:
    - EFFECT: changes incoming pixels. Declare a clip input,
      {"name": "image", "type": "image"}, and read it with `sample_image(uv)`.
      It lands on the app's Effects tab and is dark until a clip plays through it.
    - GENERATOR: makes its picture from nothing. Declare no such input. It lands on
      the Generators tab and plays from a deck slot like a clip.
    Skill live-engine has the details.

    `name` is the shader's fixed id. For a new shader pick a readable, specific one; a
    taken id is refused, because the library is shared and writing over a shader would
    change it in every show. To change an existing one, including your next iteration
    of one you just made, pass update=True. The operator may have given a shader a
    display name and will call it that; get_scene_context(scope=["effects"]) lists
    both, so match their words against those names. Renaming is theirs, in the app.

    The engine
    naga-validates FIRST (a broken shader returns line-mapped
    diagnostics and touches nothing), then re-applies the design scene so
    the new pipeline is pre-flight probed — the reply carries the verdict
    (green/yellow/orange, the operator's cost cue for this effect alone, or
    red) plus a thumbnail of the design composite: you SEE what you made.
    Red = refused (can't hold 30 fps even alone) — simplify and retry.

    `wgsl` is the body only: implement `fn effect(uv: vec2<f32>, mask: f32)
    -> vec4<f32>` (premultiplied RGBA, additive). Available: `state.*`
    (time/bar phase/audio), `f_param(N)`/`c_param(N)` slots, `sample_mask(uv)`,
    `region_seed()`, `region_index()`, `region_count()`, `region_centroid()`,
    `region_bbox()`. `descriptor` declares typed inputs:
    {"inputs": [{"name": "rate", "type": "float", "default": 1.0, "min": 0,
    "max": 8}, {"name": "tint", "type": "color", "default": "#ffffff"}]}.

    NOTE: the probe only runs if a design layer uses this effect — add
    one first (upsert_layer) to get a verdict + thumbnail on iteration.

    A shader that defines `fn update(uv)` (memory) also gets a film: the first design
    layer using it is simulated 10 s offscreen, and the reply adds frames at 1, 3 and
    10 s (cropped to the layer's memory) plus one line `memory: steady | grows | dies |
    blew up`; anything but steady is a bug to fix before reporting success.
    """
    catalog = (await _client.request("effect.describe", {})).get("effects", [])
    if update:
        if not any(e.get("name") == name and e.get("kind") == "user" for e in catalog):
            raise ToolError(f"no shader of yours has the id '{name}', so there is nothing to update. Check the ids in get_scene_context(scope=['effects']), or leave update off to create it.")
    else:
        labels = _effect_labels()
        clash = _name_clash(name, catalog, labels)
        if clash:
            raise ToolError(f"'{name}' is taken by {_labelled(clash, labels)}. Pick another id for a new shader, or pass update=True with name='{clash}' to change that one.")
    params: dict[str, Any] = {"name": name, "wgsl": wgsl}
    if descriptor is not None:
        params["descriptor"] = descriptor
    result = await _client.request("effect.upsert", params, timeout=20.0)
    role = "effect" if descriptor is None else "generator" if _is_generator(descriptor.get("inputs", [])) else "effect"
    reply = _apply_reply(result, f"{role} '{name}' upserted")
    if not (await _client.request("effect.describe", {"name": name})).get("memory"):
        return reply
    if (result.get("probe") or {}).get("band") == "red":
        film = ["film: not run (the probe refused the shader)."]
    else:
        try:
            film = await _memory_film(name, wgsl)
        except Exception as exc:  # the shader is written: a film failure is a line in the reply, not an error
            film = [f"film: failed before rendering: {exc}"]
    reply[0] += "\n" + film[0]
    return reply + film[1:]


@_engine_tool("Set region groups", idempotent=True)
async def set_groups(groups: dict[str, Optional[list[str]]]) -> str:
    """Create/update/remove named region groups in the pack's identity
    sidecar (facet: regions). Per-key: a list of region ids sets that group's
    membership; null (or []) removes the group. Groups are surface-level
    identity — scene selectors ({"group": "canopy"}) resolve through them,
    layers targeting a changed group re-resolve immediately, and renders
    can target one with region="group:canopy"."""
    result = await _client.request(
        "identity.setGroups", {"groups": groups}, timeout=15.0
    )
    pack = result.get("pack") or {}
    gdesc = ", ".join(
        f"{g['id']}[{len(g['members'])}]" for g in pack.get("groups", [])
    ) or "(none)"
    return f"r{result.get('rev')}: groups updated. Current groups: {gdesc}"


@_engine_tool("Set region labels", idempotent=True)
async def set_labels(labels: dict[str, Optional[str]]) -> str:
    """Set human labels on regions in the identity sidecar (facet:
    regions). Per-key: a string sets the label, null clears it. Labels are
    how the operator's surface-language ("the trunk") resolves to region ids
    — label regions early so later commands can reference them by name."""
    result = await _client.request(
        "identity.setGroups", {"labels": labels}, timeout=15.0
    )
    pack = result.get("pack") or {}
    ldesc = ", ".join(
        f"{r['id']}={r['label']!r}" for r in pack.get("regions", []) if r.get("label")
    ) or "(none)"
    return f"r{result.get('rev')}: labels updated. Labelled regions: {ldesc}"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
@_engine_tool("Design preview frame", read_only=True)
async def get_preview() -> list:
    """One JPEG frame of the DESIGN composite — what your current design leg
    looks like right now. Use after edits that reuse cached shaders (no
    probe ran, so no thumbnail came back). Strictly one-shot: subscribes,
    takes one frame, unsubscribes (a standing subscription would keep the
    design leg rendering all session)."""
    await _client.ensure_connected()
    await _client.request(
        "telemetry.subscribe", {"channels": _STANDING_CHANNELS + ["preview"]}
    )
    try:
        frame = await _client.wait_frame("preview", timeout=6.0)
        # The subscription itself wakes the demand-gated design leg, so the
        # first frame can predate its clips' first decoded frame (black
        # where a clip will be). The next one (~66 ms later) has them.
        frame = await _client.wait_frame("preview", timeout=6.0)
    finally:
        await _client.request("telemetry.subscribe", {"channels": _STANDING_CHANNELS})
    img = _image_block(frame.get("data_b64", ""))
    caption = (
        f"design composite {frame.get('width')}x{frame.get('height')} "
        f"({_client.status_header()})"
    )
    return [caption, img] if img is not None else [caption + " — image block unavailable"]
