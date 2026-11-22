"""The Gate (D8): what a hand-in must pass, in code. A refusal goes back to the Maker so it can fix it and retry.

1. Selectors resolve against this pack; an unknown one lists the valid ones.
2. Assets exist, live in the piece's folder, and are playable (HAP / DXV / still).
3. `check_frames` on each clip: **a `flash` fail never reaches the wall.** `haze` warns.
   **A hard restart:** `loop_seam` fails on a clip that looks wrong when it restarts, and all ~90 real TextureFlow clips
   surveyed pass while every hard restart tried fails (the seam over the clip's p90 step; restarts read 8+). Only a seam big enough to pop the whole wall
   (`SEAM_POP_LUMA`) is refused: `loop: "bounce"` fixes that for free, so a refusal can't cost a piece. A small subject
   vanishing at its restart only warns: a real but minor flaw, and fixing it would mean paying for another render.
4. `--still`: no warnings or errors, and `gpu_ms.total`, `layers` and `clips` are within `caps`. `gpu_ms` null means
   unmeasured (the adapter has no timestamps); that isn't the piece's fault, so it passes with a warning.
5. Stills go to the phones after the pass, best-effort, in `Conductor.submit_piece`.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, UnidentifiedImageError

from .hub import HubDown
from .still import StillReport, StillRunner, write_piece

if TYPE_CHECKING:
    from .conductor import Conductor

STILL_EXTS = {".png", ".jpg", ".jpeg"}
PLAYABLE_CODECS = {b"Hap1", b"Hap5", b"HapY", b"DXD3"}  # `video.rs::BlockFormat`
SEAM_POP_LUMA = 20.0  # mean jump on 0-255: about 8 % of the whole frame's brightness in one frame
GATE_AT = [1.0, 5.0, 9.0]  # about 10 s clips: start, middle, near the restart


@dataclass
class GateResult:
    ok: bool
    refused: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stills: list[str] = field(default_factory=list)
    gpu_ms: float | None = None


# -- what a layer references ------------------------------------------------------------------------------------------
def param_owners(layer: dict) -> Iterator[dict]:
    """The params of a layer and of each stage upstream of it."""
    for owner in [layer, *(layer.get("stages") or [])]:
        params = owner.get("params") if isinstance(owner, dict) else None
        if isinstance(params, dict):
            yield params


def image_params(layer: dict) -> Iterator[dict]:
    """Every clip binding or feed binding in a layer: `{"clip": ...}`, `{"feed": ...}`."""
    for params in param_owners(layer):
        for value in params.values():
            if isinstance(value, dict) and ("clip" in value or "feed" in value):
                yield value


def inside(path: Path, folder: Path) -> bool:
    return Path(os.path.realpath(path)).is_relative_to(os.path.realpath(folder))


# -- 1. selectors -----------------------------------------------------------------------------------------------------
def selector_problem(select: object, regions: list[dict], groups: dict[str, list[str]]) -> str | None:
    """As `scene.rs::resolve_selector`: exactly one of `all`, `region`, `group`. `region` and `group` must exist."""
    if not isinstance(select, dict):
        return "`select` must be an object: {\"region\": id}, {\"group\": id} or {\"all\": true}"
    named = [k for k in ("all", "region", "group") if select.get(k) not in (None, False)]
    if len(named) != 1:
        return "`select` must set exactly one of `all`, `region`, `group`"
    if named == ["region"] and select["region"] not in {r["id"] for r in regions}:
        valid = ", ".join(f'{r["id"]} ("{r["label"]}")' for r in regions)
        return f"unknown region {select['region']!r}. Valid regions: {valid}"
    if named == ["group"] and select["group"] not in groups:
        return f"unknown group {select['group']!r}. Valid groups: {', '.join(groups) or 'none in this pack'}"
    return None


# -- 2. assets --------------------------------------------------------------------------------------------------------
def mov_codecs(path: Path) -> set[bytes]:
    """The sample-description fourccs of a `.mov`, from its `moov` atom. Empty when it isn't a readable movie."""
    codecs: set[bytes] = set()
    with open(path, "rb") as f:
        while head := f.read(8):
            if len(head) < 8:
                break
            size, kind = struct.unpack(">I4s", head)
            header = 8
            if size == 1:
                raw = f.read(8)
                if len(raw) < 8:
                    break
                size = struct.unpack(">Q", raw)[0]
                header = 16
            if size < header:  # 0 means "to the end of the file": `moov` can't be behind that
                break
            if kind == b"moov":
                body = f.read(size - header)
                at = body.find(b"stsd")
                while at >= 0:
                    codecs.add(body[at + 16:at + 20])
                    at = body.find(b"stsd", at + 4)
                break
            f.seek(size - header, 1)
    return codecs


def asset_problem(clip: object, piece_dir: Path) -> str | None:
    if not isinstance(clip, str) or not clip:
        return f"`clip` must be a path, got {clip!r}"
    path = (piece_dir / clip) if not os.path.isabs(clip) else Path(clip)
    if not inside(path, piece_dir):
        return f"{clip}: outside the piece's folder. Render with dest=<PIECE FOLDER>"
    if not path.is_file():
        return f"{clip}: no such file in the piece's folder"
    ext = path.suffix.lower()
    if ext in STILL_EXTS:
        try:
            with Image.open(path) as im:
                im.verify()
        except (OSError, UnidentifiedImageError, SyntaxError) as exc:
            return f"{clip}: not a readable image ({exc})"
        return None
    if ext != ".mov":
        return f"{clip}: not playable. `clip` takes a HAP or DXV .mov (make_playable makes one) or a .png / .jpg"
    try:
        codecs = mov_codecs(path)
    except OSError as exc:
        return f"{clip}: unreadable ({exc})"
    if not codecs & PLAYABLE_CODECS:
        return f"{clip}: not a HAP or DXV clip. make_playable makes one"
    return None


# -- the whole check --------------------------------------------------------------------------------------------------
class Gate:
    def __init__(self, c: Conductor, stills: StillRunner) -> None:
        self.c = c
        self.stills = stills

    async def check(self, idea: str) -> GateResult:
        c = self.c
        piece = c.store.piece(idea)
        piece_dir = Path(piece["dir"])
        layers = piece["draft"]["layers"]
        caps = c.settings.current().caps
        kit = c.kit
        if kit is None:
            return GateResult(False, ["The surface isn't available right now. Try the hand-in again."])
        refused = self._static_problems(layers, piece_dir, kit.regions, kit.groups, caps)
        if refused:  # the render would only repeat these
            return GateResult(False, refused)
        result = GateResult(True)
        await self._check_clips(layers, piece_dir, result)
        scene = write_piece(piece_dir, kit.pack_dir, layers)
        report = await self.stills.run(scene, GATE_AT, piece_dir / "stills")
        apply_still_report(report, caps, result)
        result.ok = not result.refused
        return result

    @staticmethod
    def _static_problems(layers: list[dict], piece_dir: Path, regions: list[dict], groups: dict[str, list[str]],
                         caps: dict) -> list[str]:
        out: list[str] = []
        if not layers:
            out.append("The piece has no layers yet.")
        if len(layers) > int(caps["layers"]):
            out.append(f"{len(layers)} layers is over the limit of {caps['layers']}.")
        seen_clips = set()
        for layer in layers:
            if problem := selector_problem(layer.get("select"), regions, groups):
                out.append(f"layer {layer.get('id')!r}: {problem}")
            for image in image_params(layer):
                if "feed" in image:
                    out.append(f"layer {layer.get('id')!r}: a piece can't read a feed")
                    continue
                seen_clips.add(image["clip"])
                if problem := asset_problem(image["clip"], piece_dir):
                    out.append(f"layer {layer.get('id')!r}: {problem}")
        videos = [clip for clip in seen_clips if str(clip).lower().endswith(".mov")]
        if len(videos) > int(caps["clips"]):
            out.append(f"{len(videos)} clips is over the limit of {caps['clips']}.")
        return out

    async def _check_clips(self, layers: list[dict], piece_dir: Path, result: GateResult) -> None:
        loops: dict[str, str] = {}
        for layer in layers:
            for image in image_params(layer):
                clip = image["clip"]
                if str(clip).lower().endswith(".mov"):
                    # A clip used twice is judged by its plain loop, if either use loops.
                    mode = image.get("loop", "loop")
                    loops[clip] = "loop" if loops.get(clip) == "loop" else mode
        for clip, mode in loops.items():
            path = (piece_dir / clip) if not os.path.isabs(clip) else Path(clip)
            try:
                frames = await self.c.hub.check_frames(str(path))
            except HubDown as exc:
                result.refused.append(f"{clip}: check_frames couldn't run ({exc}), so it can't go on the wall yet. "
                                      "Try the hand-in again.")
                continue
            apply_frames(clip, frames, mode, result)


def apply_frames(clip: str, frames: dict, loop_mode: str, result: GateResult) -> None:
    """`check_frames`' verdict on one clip. `loop_seam` only means something on a clip that restarts."""
    checks = frames.get("checks") or {}
    flash = checks.get("flash") or {}
    if flash.get("status") == "fail":
        result.refused.append(
            f"{clip}: flash fail, {flash.get('max_flashes_per_s')} large flashes per second "
            f"(limit {flash.get('limit')}). It can't go on the wall: redo it with slower, smaller changes of light.")
    elif not flash:
        result.refused.append(f"{clip}: check_frames gave no flash reading, so it can't go on the wall.")
    if (checks.get("haze") or {}).get("status") == "warn":
        result.warnings.append(f"{clip}: haze, its black is lifted (floor {checks['haze'].get('floor_luma')}), "
                               "which washes the wall.")
    seam = checks.get("loop_seam") or {}
    if loop_mode == "loop" and seam.get("status") == "fail":
        if float(seam.get("seam_luma") or 0.0) >= SEAM_POP_LUMA:
            result.refused.append(
                f"{clip}: its restart pops the whole wall (jump {seam.get('seam_luma')} of 255). Set "
                '`"loop": "bounce"` on it, which is free, or re-render it to end where it starts.')
        else:
            result.warnings.append(f"{clip}: a small jump at the restart (jump {seam.get('seam_luma')} of 255).")


def apply_still_report(report: StillReport, caps: dict, result: GateResult) -> None:
    for error in report.errors:
        where = f"layer {error.get('layer')!r}" if error.get("layer") else "the piece"
        line = f", line {error['line']}" if error.get("line") else ""
        result.refused.append(f"{where}{line}: {error.get('message')}")
    if not report.ok and not report.errors:
        result.refused.append("The still render failed without saying why.")
    result.refused.extend(f"still render warning: {w}" for w in report.warnings)
    if report.ok:
        if report.gpu_ms is None:
            result.warnings.append("GPU cost couldn't be measured on this machine.")
        elif report.gpu_ms > float(caps["gpu_ms"]):
            result.refused.append(f"GPU cost {report.gpu_ms:.1f} ms is over the limit of {caps['gpu_ms']} ms: simplify "
                                  "the heaviest shader or drop a layer.")
        if report.layers > int(caps["layers"]):
            result.refused.append(f"{report.layers} layers is over the limit of {caps['layers']}.")
        if report.clips > int(caps["clips"]):
            result.refused.append(f"{report.clips} clips is over the limit of {caps['clips']}.")
    result.stills = report.stills
    result.gpu_ms = report.gpu_ms
