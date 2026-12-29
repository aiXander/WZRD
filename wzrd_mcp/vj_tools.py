"""The VJ's tools: an agent playing the wall live, for a night with nobody at the desk.

They exist beside the authoring tools (`engine_tools.py`, the draft only) because a night is
another job: hours long, steered in a few words from a phone. So every reply is short, says
the state as it is now (an older one is never needed), and tiles go by name, never by path.
The acts run in the app through the operator's own actions (`desk.py`), which refuses them
while the AGENT switch is off. Craft: skill `vj-night`.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from pydantic import BaseModel, ConfigDict, Field

from . import deck_rows, desk, library, project, stills
from .engine_tools import _STANDING_CHANNELS, _brief, _client, _effect_labels, _name_key
from .server import tool

_LINES = 60  # tiles one read lists


# -- the show's tiles, by name -----------------------------------------------------
def _doc() -> tuple[Path, dict]:
    folder = project.project_dir(project.active_project())
    try:
        return folder, json.loads((folder / "decks.json").read_text())
    except (OSError, ValueError) as exc:
        raise ToolError(f"this show's decks can't be read: {exc}") from exc


def _pretty(name: str) -> str:
    return re.sub(r"[_\-]+", " ", name).strip().capitalize()


def _row_name(key: str, doc: dict) -> str:
    layer = deck_rows.row_layer(key)
    if layer is None:
        return "Unassigned"
    return ((doc.get("layers") or {}).get(layer) or {}).get("label") or _pretty(layer)


def _row_id(name: str, doc: dict) -> str:
    """The layer behind a row's name (as vj_status and vj_tiles write it), or its id."""
    rows = {k for d in doc.get("decks") or [] for k in d.get("rows") or {}} | {
        deck_rows.layer_row(i) for i in doc.get("layers") or {}}
    ids = {k: deck_rows.row_layer(k) for k in rows if deck_rows.row_layer(k)}
    hits = {i for k, i in ids.items() if i == name} or {
        i for k, i in ids.items() if _name_key(name) in (_name_key(i), _name_key(_row_name(k, doc)))}
    if len(hits) != 1:
        raise ToolError(f"{'several rows are' if hits else 'no row is'} called {name!r}; rows: "
                        + ", ".join(sorted(f"{_row_name(k, doc)} [{i}]" for k, i in ids.items())))
    return hits.pop()


def _tiles(deck: dict, labels: dict[str, str]) -> list[dict]:
    """The deck's filled slots in order, each {name, row, slot}; a name used twice counts on: "Smoke 2"."""
    out, used = [], {}
    for row, slots in (deck.get("rows") or {}).items():
        for slot in slots or []:
            if not slot:
                continue
            fx = slot.get("generator")
            base = (labels.get(fx) or _pretty(fx)) if fx else Path(slot["path"]).stem
            n = used[_name_key(base)] = used.get(_name_key(base), 0) + 1
            out.append({"name": base if n == 1 else f"{base} {n}", "row": row, "slot": slot})
    return out


def _deck(name: str, doc: dict) -> dict:
    decks = doc.get("decks") or []
    hit = next((d for d in decks if d.get("name") == name), None) or next(
        (d for d in decks if _name_key(str(d.get("name"))) == _name_key(name)), None)
    if not hit:
        raise ToolError(f"no deck {name!r}; decks: {', '.join(str(d.get('name')) for d in decks)}")
    return hit


def _find_tile(name: str, layer: str, deck: dict, labels: dict[str, str]) -> dict:
    """The deck's tile called *name*: on this row first, then on its other rows; exact, else the one that contains it."""
    tiles, key = _tiles(deck, labels), _name_key(name)
    mine = [t for t in tiles if t["row"] == deck_rows.layer_row(layer)]
    for pool in (mine, tiles):
        for fits in (lambda t: _name_key(t["name"]) == key, lambda t: key and key in _name_key(t["name"])):
            hits = [t for t in pool if fits(t)]
            if len(hits) == 1:
                return hits[0]["slot"]
            if hits:
                raise ToolError(f"{name!r} fits several tiles: {', '.join(t['name'] for t in hits)}")
    raise ToolError(f"no tile {name!r} in deck {deck['name']!r}; on that row: {', '.join(t['name'] for t in mine) or 'none'}")


def _facts(tiles: list[dict]) -> None:
    """Adds `about` (what it looks like, what the operator said of it) and `thumb` to each tile."""
    paths = [t["slot"]["path"] for t in tiles if not t["slot"].get("generator")]
    known: dict[str, dict] = {}
    if paths:
        marks = ",".join("?" * len(paths))
        known = {r["path"]: library._item(r) for r in library.query(f"{library._ITEM_SQL} WHERE f.path IN ({marks})", paths)}
    for t in tiles:
        slot, fx = t["slot"], t["slot"].get("generator")
        facts: list[str] = []
        if fx:
            try:
                facts.append(_brief({**stills.library_descriptor(fx, ""), "name": fx}))
            except (OSError, ValueError):
                facts.append("its shader is missing")
            preview = Path(stills.effects_library()) / fx / "preview.jpg"
            t["thumb"] = str(preview) if preview.is_file() else None
        else:
            item = known.get(slot["path"], {})
            if item.get("duration_s"):
                facts.append(f"{item['duration_s']:.0f}s")
            if item.get("score") is not None:
                facts.append(f"score {item['score']}")
            facts += [", ".join([*item.get("tags", []), *item.get("agent_tags", [])]), item.get("notes") or ""]
            t["thumb"] = item.get("thumb")
        if beats := (slot.get("settings") or {}).get("beats"):
            facts.append(f"{beats:g} beats")
        if (slot.get("auto") or {}).get("off"):
            facts.append("auto-play skips it")
        t["about"] = " · ".join(f for f in facts if f)


def _contact_sheet(tiles: list[dict], folder: Path) -> Optional[Image]:
    """The tiles' pictures, numbered as listed; None when none has one."""
    from PIL import Image as Pil, ImageDraw

    cols, w, h = 6, 160, 90
    sheet = Pil.new("RGB", (cols * w, -(-len(tiles) // cols) * h))
    drawn = 0
    for n, t in enumerate(tiles):
        own = t["slot"].get("thumb")
        path = folder / ".wzrd" / "thumbs" / own if own else t.get("thumb")
        x, y = (n % cols) * w, (n // cols) * h
        try:
            with Pil.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((w, h))
                sheet.paste(im, (x + (w - im.width) // 2, y + (h - im.height) // 2))
            drawn += 1
        except (OSError, AttributeError, TypeError):
            pass  # no picture: its number still shows where it sits
        ImageDraw.Draw(sheet).text((x + 4, y + 3), str(n + 1), fill=(255, 220, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    if not drawn:
        return None
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    return Image(data=buf.getvalue(), format="jpeg")


# -- what the room sounds and looks like ----------------------------------------------
async def _sound(seconds: float = 1.5) -> str:
    """The music in one line, off the engine's audio channel (an agent can't hear it)."""
    frames: list[dict] = []
    try:
        await _client.request("telemetry.subscribe", {"channels": [*_STANDING_CHANNELS, "audio"]})
        try:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                frames.append(await _client.wait_frame("audio", timeout=1.0))
        finally:
            await _client.request("telemetry.subscribe", {"channels": _STANDING_CHANNELS})
    except ToolError as exc:
        return f"sound: unknown ({exc})"
    def band(name: str) -> str:
        v = [f.get(f"band_{name}") or 0 for f in frames]
        return f"{name} {sum(v) / len(v):.2f} (peak {max(v):.2f})"
    bpm = frames[-1].get("bpm") or 0
    return (f"sound, last {seconds:g}s: {band('low')} · {band('mid')} · {band('high')} · "
            + (f"tempo heard ≈{bpm:.0f} bpm" if bpm else "no tempo heard"))


def _light(jpeg: bytes) -> float:
    from PIL import Image as Pil, ImageStat

    return ImageStat.Stat(Pil.open(io.BytesIO(jpeg)).convert("L")).mean[0] / 255


# -- tools ---------------------------------------------------------------------------
def _vj(title: str, **hints):
    return tool(title=title, tags={"vj"}, **hints)


@_vj("The wall now", read_only=True)
async def vj_status() -> str:
    """The whole wall as it is this second, in a few lines: every row (the tile it plays and for how long, opacity, effects with the dials that aren't at their default, auto-play), the masters and master effects, tempo, what the music does, problems, and your own last acts. Older replies are out of date the moment you read this: it is all you need after a break or a compaction. Works with the AGENT switch off too."""
    text, sound = await asyncio.gather(desk.ask("status", {}), _sound())
    return f"{text}\n{sound}"


@_vj("Look at the wall", read_only=True)
async def vj_look(seconds: Annotated[float, Field(ge=0, le=8)] = 2.0) -> list:
    """See the wall: four frames over `seconds` in one small picture (the desk's stage, so the building's photo is mixed in), and the light level over that time, which shows flashing the frames can miss. 0 = one frame."""
    n = 1 if seconds == 0 else 12
    shots: list[bytes] = []
    leg = ""
    for i in range(n):
        began = time.monotonic()
        try:
            snap = await _client.request("preview.snapshot", {"width": 384})
        except ToolError as exc:
            raise ToolError(f"no picture: the desk's stage isn't on screen (it needs the Show room open). "
                            f'view_media(["design"]) draws the draft instead, which mirrors the wall while you play. ({exc})') from exc
        shots.append(base64.b64decode(snap["data_b64"]))
        leg = snap.get("leg", "")
        if i < n - 1:
            await asyncio.sleep(max(0.0, seconds / (n - 1) - (time.monotonic() - began)))
    from PIL import Image as Pil

    light = [_light(s) for s in shots]
    picked = [Pil.open(io.BytesIO(shots[i])) for i in ([0] if n == 1 else [0, 4, 7, 11])]
    w, h = picked[0].size
    sheet = Pil.new("RGB", (w * min(2, len(picked)), h * -(-len(picked) // 2)))
    for i, im in enumerate(picked):
        sheet.paste(im, ((i % 2) * w, (i // 2) * h))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    text = "light: " + " ".join(f"{v:.2f}" for v in light)
    if n > 1:
        jump = max(abs(a - b) for a, b in zip(light, light[1:]))
        text += f" · biggest jump between two frames {jump:.2f}"
    if leg == "design":
        text += "\nNOTE: the desk's stage shows the draft (CUE), not the wall"
    return [text, Image(data=buf.getvalue(), format="jpeg")]


@_vj("The show's tiles", read_only=True, idempotent=True)
async def vj_tiles(deck: Optional[str] = None, find: Optional[str] = None, look: bool = False) -> Any:
    """What there is to play. No arguments: the decks, with how many tiles each row has. `deck`: its tiles by row, with what each looks like and the operator's score (0–9) and notes. `find` ("smoke gold"): tiles in every deck (or in `deck`) matching any word. `look` adds a contact sheet of their pictures, numbered as listed (about 1k tokens)."""
    def read() -> tuple[Path, dict, list[tuple[str, dict]], int]:
        folder, doc = _doc()
        labels = _effect_labels()
        decks = [_deck(deck, doc)] if deck else doc.get("decks") or []
        tiles = [(d["name"], t) for d in decks for t in _tiles(d, labels)]
        if not deck and not find:
            return folder, doc, tiles, len(tiles)
        words = [w for w in re.split(r"[\s,]+", (find or "").lower()) if w]
        if not words:
            _facts([t for _, t in tiles[:_LINES]])
            return folder, doc, tiles[:_LINES], len(tiles)
        _facts([t for _, t in tiles])
        def score(x: tuple[str, dict]) -> int:
            hay = f"{x[0]} {x[1]['name']} {x[1]['slot'].get('generator') or ''} {x[1]['about']}".lower()
            return sum(w in hay for w in words)
        hits = sorted((x for x in tiles if score(x)), key=lambda x: -score(x))
        return folder, doc, hits[:_LINES], len(hits)

    folder, doc, tiles, total = await asyncio.to_thread(read)
    if not deck and not find:
        counts: dict[str, dict[str, int]] = {}
        for name, t in tiles:
            row = _row_name(t["row"], doc)
            counts.setdefault(name, {})[row] = counts.get(name, {}).get(row, 0) + 1
        return "\n".join([f"{len(counts)} decks (row: tiles):"] + [
            f"  {name}: " + ", ".join(f"{r} {n}" for r, n in rows.items()) for name, rows in counts.items()])
    if not tiles:
        return f"nothing matches {find!r}" if find else f"deck {deck!r} is empty"
    lines, last = [f"{total} tiles" + (f", the first {len(tiles)}" if total > len(tiles) else "") + ":"], None
    for n, (name, t) in enumerate(tiles, 1):
        head = f"{_row_name(t['row'], doc)}" + ("" if deck else f" in {name}")
        if head != last:
            lines.append(f" {head}")
            last = head
        lines.append(f"  {n}. {t['name']}" + (f" — {t['about']}" if t["about"] else ""))
    text = "\n".join(lines)
    sheet = await asyncio.to_thread(_contact_sheet, [t for _, t in tiles], folder) if look else None
    return [text, sheet] if sheet else text


@_vj("Play tiles on the wall")
async def vj_play(
    deck: Annotated[str, Field(description="The deck the tiles come from.")],
    tiles: Annotated[dict[str, Optional[str]], Field(description='Row → tile name, null stops the row: {"Faces": "gold dust", "Windows": null}. Rows and tiles as vj_status and vj_tiles name them; part of a tile\'s name will do if only one fits. Rows you leave out play on.')],
    at: Annotated[Literal["now", "bar"], Field(description="bar: on the next bar line of the tempo that is set.")] = "now",
) -> str:
    """Play tiles on the wall, one per row, all together. Each row crossfades over the clip-fade master and keeps its effects; its auto-play goes on in this deck. The reply is those rows as they are now."""
    def plan() -> list[dict]:
        _, doc = _doc()
        d, labels = _deck(deck, doc), _effect_labels()
        rows = {_row_id(r, doc): t for r, t in tiles.items()}
        return [{"layer": i, "slot": _find_tile(t, i, d, labels) if t else None} for i, t in rows.items()], d["name"]
    if not tiles:
        raise ToolError("tiles is empty: name at least one row")
    plays, name = await asyncio.to_thread(plan)
    return await desk.ask("play", {"plays": plays, "deck": name, "at": at})


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RowMix(_Strict):
    opacity: Optional[float] = Field(None, ge=0, le=1)
    auto: Optional[Literal["off", "next", "shuffle"]] = Field(None, description="Auto-play: the row steps through its deck row by itself, in order or shuffled.")
    deck: Optional[str] = Field(None, description="The deck auto-play steps through (default: the one shown on the desk; vj_play moves it along).")
    hold_s: Optional[float] = Field(None, ge=0, le=3600, description="Seconds each tile plays under auto-play; 0 = one loop of a clip, 8 bars of a generator.")


@_vj("Masters, faders, auto-play", idempotent=True)
async def vj_mix(
    brightness: Annotated[Optional[float], Field(ge=0, le=1.5, description="The whole wall's light; 1 = normal, 0 = blackout.")] = None,
    saturation: Annotated[Optional[float], Field(ge=0, le=2, description="1 = as made, 0 = white light.")] = None,
    speed: Annotated[Optional[float], Field(ge=0, le=5, description="Every animation's speed; 1 = normal.")] = None,
    audio: Annotated[Optional[float], Field(ge=0, le=1, description="How hard everything bound to audio reacts. At 0 nothing does.")] = None,
    clip_fade_s: Annotated[Optional[float], Field(ge=0, le=30, description="How long a tile takes to replace another.")] = None,
    bpm: Annotated[Optional[float], Field(ge=20, le=400, description="The tempo that clocks and beat-synced clips follow.")] = None,
    rows: Annotated[Optional[dict[str, RowMix]], Field(description='Row → {"opacity": 0.5} and/or its auto-play {"auto": "shuffle", "deck": "peak", "hold_s": 40}.')] = None,
    over_s: Annotated[float, Field(ge=0, le=600, description="Ride the faders there over this many seconds (masters and opacity); 0 = jump.")] = 3.0,
) -> str:
    """The mixer: the masters (the whole wall at once), each row's opacity and auto-play, the tempo. Set only what changes. Returns at once while a glide runs; the operator's hand on a fader ends its glide."""
    masters = {k: v for k, v in {"brightness": brightness, "saturation": saturation, "speed": speed, "audio": audio,
                                 "clip_fade_s": clip_fade_s, "bpm": bpm}.items() if v is not None}
    def plan() -> dict:
        if not rows:
            return {}
        _, doc = _doc()
        out = {}
        for name, r in rows.items():
            r = r if isinstance(r, RowMix) else RowMix(**r)
            row = r.model_dump(exclude_none=True)
            if r.deck:
                row["deck"] = _deck(r.deck, doc)["name"]
            out[_row_id(name, doc)] = row
        return out
    by_row = await asyncio.to_thread(plan)
    if not masters and not by_row:
        raise ToolError("nothing to change: name a master or a row")
    return await desk.ask("mix", {"masters": masters, "rows": by_row, "over_s": over_s})


@_vj("Effects and dials on the wall")
async def vj_fx(
    row: Annotated[str, Field(description='A row, or "master" for the whole wall.')],
    effect: Annotated[str, Field(description="The effect's id or the operator's name for it. Search with get_scene_context(find=\"glitch\").")],
    strength: Annotated[Optional[float], Field(ge=0, le=1, description="0 = bypassed, 1 = full. New effects go to 1 unless you say otherwise.")] = None,
    dials: Annotated[Optional[dict[str, Any]], Field(description='Dial → a number, a choice\'s name, "#rrggbb", null (default), or a driver that moves it: {"driver": "audio.onset", "band": "low", "decay": 0.2, "range": [0.2, 1]} (on each kick), {"driver": "audio.band", "band": "mid", "range": [0, 1]} (follows the level), {"driver": "clock.bars", "n": 4, "shape": "sine", "range": [0, 1]}.')] = None,
    remove: bool = False,
    over_s: Annotated[float, Field(ge=0, le=120, description="Ride strength and plain numbers there over this many seconds.")] = 1.0,
) -> str:
    """Add, change or remove one effect on a row or on the whole wall. An effect that isn't there yet is added at the end of the chain and fades in; one that is there is changed. Also sets the dials of the generator a row plays (name it as `effect`). Effects stay on the row when its tile changes. A heavy new shader is tested on the draft first, about a second."""
    if remove and (dials or strength is not None):
        raise ToolError("remove= takes the effect off: leave dials and strength out")
    def plan() -> str:
        return "master" if row.strip().lower() == "master" else _row_id(row, _doc()[1])
    return await desk.ask("fx", {"layer": await asyncio.to_thread(plan), "effect": effect, "strength": strength,
                                 "dials": dials or {}, "remove": remove, "over_s": over_s})


@_vj("Send the draft to the wall")
async def vj_draft(action: Literal["take", "clear"], at: Literal["now", "bar"] = "now") -> str:
    """The way to the wall for what the authoring tools (upsert_layer, set_params, remove_layer) build on the draft: `take` crossfades the wall to the whole draft, `clear` drops it back to what the wall plays. A new layer, another target, a blend mode: write it there, look (view_media("design")), then take."""
    return await desk.ask("draft", {"action": action, "at": at})
