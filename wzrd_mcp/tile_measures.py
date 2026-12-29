"""What each deck tile does, measured once before the night, so an agent picks by numbers
("strobing", "dark", "red") instead of by a still: `vj_measure` fills it, `vj_tiles` shows it.

Clips go through `wzrd.timeline` (the engine of `check_frames`), generators through the same
offline render, hearing silence. Kept in `<show>/.wzrd/tile_measures.json`, keyed by what was
measured (file + mtime, or shader + dials), so a changed tile is simply unmeasured again.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from . import stills

_FILE = "tile_measures.json"
#: Read off 138 clips of the masks show (2026-12-29): the bounds split them about evenly.
_LIGHT = ((0.15, "dark"), (0.30, "medium light"), (9, "bright"))  # mean light as the eye takes it, 0..1
_SPEED = ((1, "still"), (5, "slow"), (15, "moving"), (1e9, "fast"))  # its fast moments, % of the width a second
_FLICKER = 8.0  # % of the lit picture blinking 3+/s
_HUES = ("red", "orange", "yellow", "lime", "green", "mint", "cyan", "azure", "blue", "violet", "magenta", "pink")


def key(slot: dict) -> Optional[str]:
    """What this tile's measure is filed under; None = nothing there to measure."""
    fx = slot.get("generator")
    path = Path(stills.effects_library()) / fx / "shader.wgsl" if fx else Path(slot["path"])
    try:
        mtime = int(path.stat().st_mtime)
    except OSError:
        return None
    if fx:
        dials = hashlib.sha1(json.dumps(slot.get("params") or {}, sort_keys=True).encode()).hexdigest()[:8]
        return f"{fx}#{dials}@{mtime}"
    return f"{path}@{mtime}"


def load(show: Path) -> dict[str, dict]:
    try:
        return json.loads((show / ".wzrd" / _FILE).read_text())
    except (OSError, ValueError):
        return {}


def save(show: Path, measures: dict[str, dict]) -> None:
    path = show / ".wzrd" / _FILE
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(measures, indent=0))
    os.replace(tmp, path)


def colours(frames: np.ndarray) -> list[str]:
    """The one or two hues that make most of the light; "white" when little of it is coloured."""
    px = frames[:: max(1, len(frames) // 40)].reshape(-1, 3).astype(np.float32) / 255
    px = px[px.max(1) > 0.1] ** 2.2
    if not len(px):
        return []
    top, low = px.max(1), px.min(1)
    chroma = top - low
    if chroma.sum() < 0.25 * top.sum():
        return ["white"]
    r, g, b = px.T
    c = np.maximum(chroma, 1e-6)
    hue = np.where(top == r, ((g - b) / c) % 6, np.where(top == g, (b - r) / c + 2, (r - g) / c + 4))
    share = np.bincount(np.round(hue * 2).astype(int) % 12, weights=chroma, minlength=12) / chroma.sum()
    best = [i for i in np.argsort(-share)[:2] if share[i] > 0.2]
    return [_HUES[i] for i in best] or ["many colours"]


def measure(frames: np.ndarray, fps: float) -> dict:
    from wzrd import timeline as tl

    light = float(np.sqrt(np.mean((frames[:: max(1, len(frames) // 60)].max(-1) / 255.0) ** 2.2)))
    out: dict = {"light": round(light, 2), "colours": colours(frames)}
    if len(frames) >= 12:
        s = tl.measure(frames, fps, ["flash", "flicker", "motion"]).summary
        out |= {"flash": s["flash"]["character"], "swings": s["flash"]["swings_per_s"],
                "flicker": s["flicker"]["peak"], "speed": s["motion"]["fast"]}
    return out


def words(m: dict) -> str:
    """"pulsing 0.6/s, slow, dark, red + orange". A swing is one way, so up and back is one pulse: the
    same unit as the flashes `vj_look` counts."""
    said = []
    if "flash" in m:
        said.append(m["flash"] + (f" {m['swings'] / 2:.1f}/s" if m["swings"] >= 0.9 else ""))
        if m["flicker"] >= _FLICKER:
            said.append("small parts blink")
        said.append(next(w for bound, w in _SPEED if m["speed"] < bound))
    said.append(next(w for bound, w in _LIGHT if m["light"] < bound))
    if m["colours"]:
        said.append(" + ".join(m["colours"]))
    return ", ".join(said)
