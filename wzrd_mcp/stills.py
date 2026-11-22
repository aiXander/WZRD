"""The hub's way to render engine pictures offscreen: `render-core --still`.

A piece of the design scene (one layer, a generator on its own, or the whole scene)
goes into a temp folder as a plain scene file beside the show's conditioning maps and
wall calibration, `render-core --still` renders it at the moments asked for in its own
windowless process (it can't stall a running engine, and memory shaders are simulated
from frame 0), and the stills come back as images. Contract of the binary:
`docs/reference/render-engine.md` §2.12.

Callers: `view_media`'s `layer:` / `effect:` / `design` refs, and `upsert_effect`'s
memory film.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, Optional

# Operator faders a piece can drop: a muted layer runs no update (shader-memory K10),
# and a look at one layer is about what it does, not where its fader sits.
FADERS = ("@mute", "@solo", "@opacity")
TIMEOUT = 75.0
#: The engine's built-in effects (no descriptor on disk). Mirror of render-core/src/effects.rs,
#: the source of truth — keep in step.
BUILT_INS = ("tint", "hueCycle", "flash", "wobble", "videoClip")


def needs_clip(inputs: list[dict]) -> bool:
    """An effect needs a clip when it declares an `image` input with no default; one that
    doesn't is a generator. The hub's copy of the app's `needsClip` rule (scene.ts)."""
    return any(i.get("type") == "image" and i.get("default") is None for i in inputs)


class StillFailed(Exception):
    """The render didn't happen: no binary, a timeout, or the engine refused (the message says which)."""


def absolute_clips(params: Any, scene_dir: str) -> Any:
    """Params with every `{"clip": …}` path made absolute against the show."""
    if not isinstance(params, dict):
        return params
    out = {}
    for key, value in params.items():
        if isinstance(value, dict) and isinstance(value.get("clip"), str) and not os.path.isabs(value["clip"]):
            value = {**value, "clip": os.path.join(scene_dir, value["clip"])}
        out[key] = value
    return out


def _portable(layer: dict, scene_dir: str, drop: Iterable[str] = ()) -> dict:
    drop = set(drop)
    params = {k: v for k, v in absolute_clips(layer.get("params") or {}, scene_dir).items() if k not in drop}
    out = {**layer, "params": params}
    if layer.get("stages"):
        out["stages"] = [{**s, "params": absolute_clips(s.get("params") or {}, scene_dir)} for s in layer["stages"]]
    return out


def piece(scene: dict, layers: list[dict], scene_dir: str, *, drop: Iterable[str] = (), post: bool = False) -> dict:
    """A scene `--still` can render from a temp folder: these layers (clip paths made
    absolute, `drop` params removed), the show's pack made absolute, the transport bpm,
    and the post chain only when `post`."""
    return {
        "version": scene.get("version", 1),
        "pack": os.path.join(scene_dir, scene.get("pack", "")),
        "transport": {"bpm": (scene.get("transport") or {}).get("bpm", 120)},
        "post": [_portable(p, scene_dir) for p in scene.get("post") or []] if post else [],
        "layers": [_portable(layer, scene_dir, drop) for layer in layers],
    }


def _stage_show_files(scene_dir: str, work: str) -> None:
    """The show's conditioning maps (their index's pack made absolute, as bench.rs does)
    and its wall calibration, so the piece's surface reads match the show's."""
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


def effect_names(layers: Iterable[dict]) -> set[str]:
    """The library effects these layers (and their stages) use: not the built-ins."""
    names = set()
    for layer in layers:
        for ref in [layer.get("effect")] + [s.get("effect") for s in layer.get("stages") or []]:
            name = ref.get("name") if isinstance(ref, dict) else ref
            if isinstance(name, str) and name not in BUILT_INS:
                names.add(name)
    return names


def effects_library() -> str:
    """The effects library every show in the app shares (`WZRD_EFFECTS_ROOT` moves it)."""
    return os.environ.get("WZRD_EFFECTS_ROOT") or os.path.expanduser("~/WZRD/effects")


def is_effect_name(name: object) -> bool:
    """An effect id is its folder name: 1–64 ASCII letters, digits, `_` or `-`, so it can't leave the
    effects folder. Twin of render-core `rpc.rs::check_effect_name` (the engine's rule) — keep in step."""
    return isinstance(name, str) and 0 < len(name) <= 64 and all(
        c.isascii() and (c.isalnum() or c in "_-") for c in name)


def effects_root(scene_dir: str, names: Iterable[str]) -> str:
    """The effects folder the engine reads: the app's shared library, or a headless
    engine's `<scene_dir>/effects`; the first that holds every one of `names`."""
    library = effects_library()
    names = list(names)
    for root in (library, os.path.join(scene_dir, "effects")):
        if names and all(os.path.isfile(os.path.join(root, n, "shader.wgsl")) for n in names):
            return root
    return library


def library_descriptor(name: str, scene_dir: str) -> dict:
    """An effect's descriptor read from disk (`effects_root`), for when no engine answers
    `effect.describe` (the app closed). A library effect with no `descriptor.json` reads as
    no inputs. ValueError for a built-in (only an engine knows its inputs), a bad id, or no
    such effect."""
    if name in BUILT_INS:
        raise ValueError(f"'{name}' is built into the engine: with no engine running, nothing can describe it")
    if not is_effect_name(name):
        raise ValueError(f"{name!r} isn't an effect id (letters, digits, _ or -)")
    folder = Path(effects_root(scene_dir, [name])) / name
    if not (folder / "shader.wgsl").is_file():
        raise ValueError(f"no effect '{name}' in the effects library ({folder.parent})")
    try:
        return {"name": name, **json.loads((folder / "descriptor.json").read_text())}
    except FileNotFoundError:
        return {"name": name, "inputs": []}
    except ValueError as exc:
        raise ValueError(f"{folder / 'descriptor.json'} isn't valid JSON: {exc}") from exc


def target_box(layer: dict, scene: dict, scene_dir: str) -> Optional[list[float]]:
    """A layer's placement box in canvas uv ([x0, y0, x1, y1]), padded a little so the
    crop keeps some wall around it. None for the whole canvas or a target it can't place."""
    from fastmcp.exceptions import ToolError

    from .provenance import GROUP_PREFIX, _target

    select = layer.get("select") or {}
    region, group = select.get("region"), select.get("group")
    target = region if isinstance(region, str) else f"{GROUP_PREFIX}{group}" if isinstance(group, str) else None
    if target is None:
        return None
    try:
        pack = Path(scene_dir, scene.get("pack", ""), "pack.json")
        manifest = json.loads(pack.read_text())
        width, height = manifest["projector_resolution"]
        _, box = _target(target, pack, manifest)
    except (OSError, ValueError, KeyError, TypeError, ToolError):
        return None
    return pad_box(box, width, height) if box else None


def pad_box(box: list, width: int, height: int) -> Optional[list[float]]:
    """A placement box in canvas pixels → canvas uv, padded 8 % so a crop keeps some wall
    around it. None when that is the whole canvas."""
    pad_x, pad_y = (box[2] - box[0]) * 0.08, (box[3] - box[1]) * 0.08
    uv = [(box[0] - pad_x) / width, (box[1] - pad_y) / height, (box[2] + pad_x) / width, (box[3] + pad_y) / height]
    uv = [min(max(v, 0.0), 1.0) for v in uv]
    return None if uv == [0.0, 0.0, 1.0, 1.0] else uv


def crop(image, box: Optional[list[float]]):
    """A PIL image cropped to a uv box (as `still.json`'s memory boxes are)."""
    if not box or len(box) != 4:
        return image
    w, h = image.size
    x0, x1 = sorted((min(max(box[0], 0.0), 1.0) * w, min(max(box[2], 0.0), 1.0) * w))
    y0, y1 = sorted((min(max(box[1], 0.0), 1.0) * h, min(max(box[3], 0.0), 1.0) * h))
    x0, y0 = int(x0), int(y0)
    return image.crop((x0, y0, max(int(round(x1)), x0 + 1), max(int(round(y1)), y0 + 1)))


async def render(
    scene: dict,
    scene_dir: str,
    at: Iterable[float],
    *,
    effects: str,
    surface: Optional[float] = None,
    scale: float = 0.5,
    timeout: float = TIMEOUT,
    audio: Optional[tuple[float, float, float]] = None,
    cost: bool = False,
) -> dict:
    """Render `scene` (a `piece`) at the moments `at` (seconds). Returns `still.json`
    with `images`: one RGB PIL image per still, in `stills` order. `surface` None keeps
    the binary's default (the Show stage's PREVIEW view); 0 = the projector signal, 1 = the
    wall. `audio` = the (low, mid, high) levels the scene hears, None = every band at 1.
    `cost` runs the binary's GPU-cost window after the stills (`gpu_ms`, about +2.3 s;
    the composite is measured at canvas size whatever `scale`). Raises StillFailed."""
    from wzrd.wall_model import engine_binary

    binary = engine_binary()
    if not binary.is_file():
        raise StillFailed(f"no engine binary at {binary} (cargo build --release in render-core/, or set WZRD_RENDER_CORE)")
    work = tempfile.mkdtemp(prefix="wzrd_still_")
    scene_path = os.path.join(work, "scene.json")

    def stage() -> None:  # file work off the hub's event loop (the app polls it meanwhile)
        _stage_show_files(scene_dir, work)
        with open(scene_path, "w") as f:
            json.dump(scene, f)

    try:
        await asyncio.to_thread(stage)
        out_dir = os.path.join(work, "out")
        command = [str(binary), "--still", "--scene", scene_path, "--effects", effects,
                   "--at", ",".join("%g" % t for t in at), "--out", out_dir, "--scale", "%g" % scale]
        if not cost:
            command.append("--no-cost")
        if surface is not None:
            command += ["--surface", "%g" % surface]
        if audio is not None:
            command += ["--audio", ",".join("%g" % v for v in audio)]
        if shutil.which("nice"):  # it may run beside a projector; K11's pacing guards the GPU
            command = ["nice", "-n", "10", *command]
        proc = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "RUST_LOG": "error"})
        try:
            _, err = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise StillFailed(f"render-core --still timed out after {timeout:.0f} s")
        report = await asyncio.to_thread(_read_report, os.path.join(out_dir, "still.json"))
        if proc.returncode != 0 or not report.get("ok", False):
            errors = report.get("errors") or []
            why = "; ".join(_error_line(e) for e in errors[:3]) or err.decode(errors="replace").strip()[-400:]
            raise StillFailed(f"render-core --still failed (exit {proc.returncode}): {why or 'no message'}")
        report["images"] = await asyncio.to_thread(_decode, report.get("stills") or [])
        return report
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _read_report(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _decode(stills: list[dict]) -> list:
    from PIL import Image

    images = []
    for still in stills:
        with Image.open(still["path"]) as im:
            images.append(im.convert("RGB"))
    return images


def _error_line(error: dict) -> str:
    where = f"layer {error['layer']!r}" if error.get("layer") else ""
    if error.get("line"):
        where += f" line {error['line']}" + (f":{error['col']}" if error.get("col") else "")
    return f"{where}: {error.get('message', '')}" if where else error.get("message", "")
